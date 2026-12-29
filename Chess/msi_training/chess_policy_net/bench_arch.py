#!/usr/bin/env python3
"""Benchmark Chess Transformer (Lc0-BT style) vs SE-ResNet on MSI RTX 3060 Laptop GPU."""
import gc, math, time, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda")
IN_PLANES = 20
POLICY_DIM = 4168  # 64*64 + 72 underpromotions


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d, mult=8 / 3):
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
    def __init__(self, d, n_heads, hidden=32, gen_sz=256):
        super().__init__()
        self.compress = nn.Linear(d, hidden, bias=False)
        self.fc1 = nn.Linear(64 * hidden, gen_sz, bias=True)
        self.ln1 = nn.LayerNorm(gen_sz)
        self.fc2 = nn.Linear(gen_sz, n_heads * gen_sz, bias=True)
        self.ln2 = nn.LayerNorm(gen_sz)
        self.n_heads = n_heads
        self.gen_sz = gen_sz

    def forward(self, x, smol_weight):
        # x: (B, 64, d), smol_weight: (gen_sz, 4096) shared across layers
        B = x.shape[0]
        h = self.compress(x).reshape(B, -1)
        h = self.ln1(F.silu(self.fc1(h)))
        h = self.fc2(h).reshape(B, self.n_heads, self.gen_sz)
        h = self.ln2(F.silu(h))
        # (B, H, gen_sz) @ (gen_sz, 4096) -> (B, H, 64, 64)
        return (h @ smol_weight).reshape(B, self.n_heads, 64, 64)


class BTBlock(nn.Module):
    def __init__(self, d, n_heads, smol_gen_sz=128):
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
    def __init__(self, n_layers=10, d_model=320, n_heads=8, in_planes=IN_PLANES):
        super().__init__()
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
        # Underpromotion logits from rank-6/7 tokens -> 72
        self.promo_head = nn.Linear(d_model * 16, 72)

        # Value head (WDL 3-class + scalar cp)
        self.val_proj = nn.Linear(d_model, 32)
        self.val_fc1 = nn.Linear(64 * 32, 128)
        self.val_wdl = nn.Linear(128, 3)
        self.val_cp = nn.Linear(128, 1)

    def forward(self, x):
        # x: (B, C, 8, 8) -> (B, 64, C)
        B = x.shape[0]
        t = x.flatten(2).transpose(1, 2)
        t = self.in_proj(t) + self.pos_emb
        for blk in self.blocks:
            t = blk(t, self.smol_weight)
        t = self.norm_out(t)

        # Policy: (B, 64, p) @ (B, p, 64) -> (B, 4096)
        q = self.pol_q(t)
        k = self.pol_k(t)
        main_pol = torch.bmm(q, k.transpose(1, 2)).reshape(B, 4096) * self.pol_scale
        # Ranks 6 and 7 are squares 48..63
        promo_pol = self.promo_head(t[:, 48:64, :].reshape(B, -1))
        policy = torch.cat([main_pol, promo_pol], dim=-1)

        # Value
        v = F.silu(self.val_proj(t)).reshape(B, -1)
        v = F.silu(self.val_fc1(v))
        wdl = self.val_wdl(v)
        cp = self.val_cp(v).squeeze(-1)
        return policy, wdl, cp


class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.se1 = nn.Linear(c, c // r)
        self.se2 = nn.Linear(c // r, c)

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        s = h.mean(dim=(2, 3))
        s = torch.sigmoid(self.se2(F.silu(self.se1(s)))).unsqueeze(-1).unsqueeze(-1)
        return F.silu(x + h * s)


class SEResNet(nn.Module):
    def __init__(self, n_blocks=12, c=192, in_planes=IN_PLANES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[SEBlock(c) for _ in range(n_blocks)])
        self.pol_conv = nn.Sequential(
            nn.Conv2d(c, 80, 1, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(),
        )
        self.pol_fc = nn.Linear(80 * 64, POLICY_DIM)
        self.val_conv = nn.Sequential(
            nn.Conv2d(c, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.val_fc1 = nn.Linear(32 * 64, 128)
        self.val_wdl = nn.Linear(128, 3)
        self.val_cp = nn.Linear(128, 1)

    def forward(self, x):
        h = self.blocks(self.stem(x))
        p = self.pol_fc(self.pol_conv(h).flatten(1))
        v = F.silu(self.val_fc1(self.val_conv(h).flatten(1)))
        return p, self.val_wdl(v), self.val_cp(v).squeeze(-1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def bench_one(name, build_fn, bs, dtype, use_compile=False, channels_last=False, fused=True, steps=25, warmup=6):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model = build_fn().to(DEVICE)
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        n_params = count_params(model)
        if use_compile:
            model = torch.compile(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=fused)
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

        x = torch.randn(bs, IN_PLANES, 8, 8, device=DEVICE)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        target_pol = torch.randint(0, POLICY_DIM, (bs,), device=DEVICE)
        target_wdl = torch.randint(0, 3, (bs,), device=DEVICE)
        target_cp = torch.randn(bs, device=DEVICE)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                pol, wdl, cp = model(x)
                loss = (F.cross_entropy(pol, target_pol)
                        + 0.5 * F.cross_entropy(wdl, target_wdl)
                        + 0.5 * F.mse_loss(torch.tanh(cp), torch.tanh(target_cp)))
            if dtype == torch.float16:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        pos_per_s = (bs * steps) / dt
        peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
        res_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
        print(f"{name:28s} | params={n_params/1e6:5.2f}M | bs={bs:3d} | {str(dtype).split('.')[-1]:8s} | comp={int(use_compile)} | cl={int(channels_last)} | fused={int(fused)} | {pos_per_s:7.0f} pos/s | alloc={peak_mib:6.0f}MiB | res={res_mib:6.0f}MiB")
        del model, opt, scaler, x
        gc.collect()
        torch.cuda.empty_cache()
        return pos_per_s, peak_mib, res_mib, n_params
    except torch.cuda.OutOfMemoryError:
        print(f"{name:28s} | bs={bs:3d} | {str(dtype).split('.')[-1]:8s} | comp={int(use_compile)} | OOM")
        gc.collect()
        torch.cuda.empty_cache()
        return None
    except Exception as e:
        print(f"{name:28s} | ERR: {type(e).__name__}: {e}")
        gc.collect()
        torch.cuda.empty_cache()
        return None


print("=== PART 1: ARCHITECTURE SWEEP (bf16, fused AdamW, eager) ===")
configs = [
    ("BT-8L-256d (8h)",   lambda: ChessTransformer(8, 256, 8),  256),
    ("BT-10L-320d (8h)",  lambda: ChessTransformer(10, 320, 8), 256),
    ("BT-12L-384d (8h)",  lambda: ChessTransformer(12, 384, 8), 192),
    ("BT-12L-384d (8h)",  lambda: ChessTransformer(12, 384, 8), 256),
    ("SE-ResNet-12x192",  lambda: SEResNet(12, 192),            256),
    ("SE-ResNet-15x256",  lambda: SEResNet(15, 256),            256),
]
for name, fn, bs in configs:
    bench_one(name, fn, bs, torch.bfloat16, use_compile=False, channels_last=("SE-ResNet" in name), fused=True)

print("\n=== PART 2: OPTIMIZATION SWEEP ON TOP CANDIDATES ===")
# Compare bf16 vs fp16, eager vs torch.compile, fused vs unfused, batch sizes
bench_one("BT-10L-320d fp16",         lambda: ChessTransformer(10, 320, 8), 256, torch.float16,  use_compile=False, fused=True)
bench_one("BT-10L-320d bf16 unfused", lambda: ChessTransformer(10, 320, 8), 256, torch.bfloat16, use_compile=False, fused=False)
bench_one("BT-10L-320d bf16 bs=384",  lambda: ChessTransformer(10, 320, 8), 384, torch.bfloat16, use_compile=False, fused=True)
bench_one("BT-10L-320d bf16 compile", lambda: ChessTransformer(10, 320, 8), 256, torch.bfloat16, use_compile=True,  fused=True)
bench_one("BT-12L-384d bf16 compile", lambda: ChessTransformer(12, 384, 8), 192, torch.bfloat16, use_compile=True,  fused=True)
bench_one("SE-ResNet-12x192 nchw",    lambda: SEResNet(12, 192),            256, torch.bfloat16, use_compile=False, channels_last=False, fused=True)
bench_one("SE-ResNet-12x192 compile", lambda: SEResNet(12, 192),            256, torch.bfloat16, use_compile=True,  channels_last=True,  fused=True)

