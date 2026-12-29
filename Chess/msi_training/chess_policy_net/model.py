#!/usr/bin/env python3
"""Lc0-BT style Chess Transformer (BT-10L-320d) for strong pure 1-ply no-lookahead play."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import chess

from board_encoding import IN_PLANES, POLICY_DIM, board_to_raw, raw_batch_to_planes, legal_mask, idx_to_move


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = 8 / 3):
        super().__init__()
        h = int(d * mult)
        h = ((h + 63) // 64) * 64
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class SmolgenBias(nn.Module):
    """Lc0-BT style dynamic position-dependent pairwise attention bias."""
    def __init__(self, d: int, n_heads: int, hidden: int = 16, gen_sz: int = 128):
        super().__init__()
        self.compress = nn.Linear(d, hidden, bias=False)
        self.fc1 = nn.Linear(64 * hidden, gen_sz, bias=True)
        self.ln1 = nn.LayerNorm(gen_sz)
        self.fc2 = nn.Linear(gen_sz, n_heads * gen_sz, bias=True)
        self.ln2 = nn.LayerNorm(gen_sz)
        self.n_heads = n_heads
        self.gen_sz = gen_sz

    def forward(self, x, smol_weight):
        B = x.shape[0]
        h = self.compress(x).reshape(B, -1)
        h = self.ln1(F.silu(self.fc1(h)))
        h = self.fc2(h).reshape(B, self.n_heads, self.gen_sz)
        h = self.ln2(F.silu(h))
        return (h @ smol_weight).reshape(B, self.n_heads, 64, 64)


class BTBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, smol_gen_sz: int = 128):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.static_bias = nn.Parameter(torch.zeros(1, n_heads, 64, 64))
        self.smolgen = SmolgenBias(d, n_heads, hidden=16, gen_sz=smol_gen_sz)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d)

    def forward(self, x, smol_weight):
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_bias = self.static_bias + self.smolgen(h, smol_weight)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class ChessTransformer(nn.Module):
    def __init__(self, n_layers: int = 10, d_model: int = 320, n_heads: int = 8, in_planes: int = IN_PLANES):
        super().__init__()
        self.cfg = dict(arch="ChessTransformer", n_layers=n_layers, d_model=d_model, n_heads=n_heads, in_planes=in_planes)
        self.in_proj = nn.Linear(in_planes, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        smol_gen_sz = 128
        self.smol_weight = nn.Parameter(torch.randn(smol_gen_sz, 4096) * 0.02)
        self.blocks = nn.ModuleList([BTBlock(d_model, n_heads, smol_gen_sz) for _ in range(n_layers)])
        self.norm_out = RMSNorm(d_model)

        # Attention-based from->to policy head (Lc0 BT style)
        p_dim = min(d_model, 128)
        self.pol_q = nn.Linear(d_model, p_dim, bias=False)
        self.pol_k = nn.Linear(d_model, p_dim, bias=False)
        self.pol_scale = 1.0 / math.sqrt(p_dim)
        self.promo_head = nn.Linear(d_model * 16, 72)

        # Value head: WDL (3-class) + scaled centipawn scalar (tanh(cp/400))
        self.val_proj = nn.Linear(d_model, 32)
        self.val_fc1 = nn.Linear(64 * 32, 128)
        self.val_wdl = nn.Linear(128, 3)
        self.val_cp = nn.Linear(128, 1)

    def forward(self, x):
        B = x.shape[0]
        t = x.flatten(2).transpose(1, 2)
        t = self.in_proj(t) + self.pos_emb
        for blk in self.blocks:
            t = blk(t, self.smol_weight)
        t = self.norm_out(t)

        q = self.pol_q(t)
        k = self.pol_k(t)
        main_pol = torch.bmm(q, k.transpose(1, 2)).reshape(B, 4096) * self.pol_scale
        promo_pol = self.promo_head(t[:, 48:64, :].reshape(B, -1))
        policy = torch.cat([main_pol, promo_pol], dim=-1)

        v = F.silu(self.val_proj(t)).reshape(B, -1)
        v = F.silu(self.val_fc1(v))
        wdl = self.val_wdl(v)
        cp = self.val_cp(v).squeeze(-1)
        return policy, wdl, cp


@torch.no_grad()
def select_move_1ply(model: nn.Module, board: chess.Board, device: torch.device, temperature: float = 0.0):
    """Pure 1-ply no-lookahead move selection from policy head."""
    p, m, fm = board_to_raw(board)
    planes = raw_batch_to_planes(p[None], m[None], np.array([fm], dtype=np.uint16))
    x = torch.from_numpy(planes).to(device)
    pol, wdl_logits, cp_val = model(x)
    logits = pol[0].float().cpu().numpy()
    mask = legal_mask(board)
    logits[~mask] = -1e9
    if temperature > 1e-4:
        scaled = (logits - logits.max()) / temperature
        probs = np.exp(scaled)
        probs[~mask] = 0.0
        probs /= probs.sum()
        idx = int(np.random.choice(POLICY_DIM, p=probs))
        top_p = float(probs[idx])
    else:
        idx = int(np.argmax(logits))
        probs = np.exp(logits - logits.max())
        probs[~mask] = 0.0
        probs /= probs.sum()
        top_p = float(probs[idx])
    mv = idx_to_move(idx, board.turn, board)
    wdl = F.softmax(wdl_logits[0].float(), dim=-1).cpu().numpy()
    return mv, top_p, wdl, float(cp_val[0].item())


if __name__ == "__main__":
    m = ChessTransformer(10, 320, 8)
    n_p = sum(p.numel() for p in m.parameters())
    print(f"BT-10L-320d params={n_p:,} ({n_p/1e6:.2f}M), fp32={n_p*4/1e6:.1f}MB, fp16/bf16={n_p*2/1e6:.1f}MB")
    b = chess.Board()
    mv, tp, wdl, cp = select_move_1ply(m.eval(), b, torch.device("cpu"))
    print("1-ply test move:", mv, "prob:", round(tp, 4), "wdl:", np.round(wdl, 3), "cp:", round(cp, 3))

