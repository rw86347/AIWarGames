#!/usr/bin/env python3
"""
HalfKP NNUE Trainer for MSI RTX 3060 (CUDA) & Apple M1 (MPS).
Architecture: HalfKP (40960 -> 256) x2 [STM, NSTM] -> 32 -> 32 -> 1 (SCReLU).
Reads all shards/shard_*.npz (both new board_packed shards AND legacy idx shards!).
Exports compact binary CDNNUE01 weights (chess_nnue.bin) for nnue_eval.h.

Fixed-validation rework (2026-12-24):
  * Validation = a FIXED set of held-out shards listed in <ckpt>/fixed_val_shards.txt
    (created once, from shards that arrived after the old ep1415 model finished, so
    they are unseen by it). Those shards are NEVER used for training. Every epoch,
    every round and every candidate model is scored on exactly the same positions.
  * Default is FRESH training from random init each round (no resume), with
    dropout on the FC layers, weight decay, cosine LR and early stopping.
  * chess_nnue.bin / best_nnue.pt are replaced ONLY if a model strictly beats the
    recorded best fixed-val MSE (seeded from the old ep1415 baseline).
  * --resume restores the old incremental behaviour (debug only).
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FT_IN      = 40960
FT_OUT     = 256
L1_DIM     = 32
L2_DIM     = 32
PAD_IDX    = 40960
MAX_PIECES = 30
EVAL_SCALE = 400.0


def board_squares_to_halfkp(sq_codes: np.ndarray):
    """
    Given sq_codes[64] with chess_rules.h piece codes (0=empty, 1..6=WP..WK, 7..12=BP..BK),
    returns (w_feats[30], b_feats[30]) uint32 padded with PAD_IDX=40960.
    """
    w_ksq = int(np.argmax(sq_codes == 6))
    b_ksq = int(np.argmax(sq_codes == 12))
    w_f = np.full(MAX_PIECES, PAD_IDX, dtype=np.int32)
    b_f = np.full(MAX_PIECES, PAD_IDX, dtype=np.int32)
    n = 0
    for sq in range(64):
        pc = int(sq_codes[sq])
        if pc == 0 or pc == 6 or pc == 12:
            continue
        is_black = pc > 6
        pt0 = (pc - 7) if is_black else (pc - 1)
        slot_w = (5 + pt0) if is_black else pt0
        slot_b = pt0 if is_black else (5 + pt0)
        w_f[n] = ((w_ksq * 10) + slot_w) * 64 + sq
        b_f[n] = (((b_ksq ^ 56) * 10) + slot_b) * 64 + (sq ^ 56)
        n += 1
        if n >= MAX_PIECES:
            break
    return w_f, b_f


def unpack_board_packed(bp: np.ndarray):
    """Unpack [N, 33] uint8 -> (w_feats[N,30], b_feats[N,30], stm[N])."""
    N = len(bp)
    w_all = np.full((N, MAX_PIECES), PAD_IDX, dtype=np.int32)
    b_all = np.full((N, MAX_PIECES), PAD_IDX, dtype=np.int32)
    stm   = (bp[:, 32] & 1).astype(np.int64)
    low  = bp[:, :32] & 0x0F
    high = (bp[:, :32] >> 4) & 0x0F
    sq_all = np.empty((N, 64), dtype=np.uint8)
    sq_all[:, 0::2] = low
    sq_all[:, 1::2] = high
    for i in range(N):
        w_all[i], b_all[i] = board_squares_to_halfkp(sq_all[i])
    return w_all, b_all, stm


def decode_legacy_idx(idx_arr: np.ndarray):
    """
    Fallback for legacy shards (without board_packed):
    In idx_arr, features are already from view_color's perspective (own pieces planes 0..5, enemy 6..11).
    Treating view_color=WHITE (stm=BLACK) preserves 100% exact symmetric HalfKP geometry!
    """
    N = len(idx_arr)
    w_all = np.full((N, MAX_PIECES), PAD_IDX, dtype=np.int32)
    b_all = np.full((N, MAX_PIECES), PAD_IDX, dtype=np.int32)
    stm   = np.ones(N, dtype=np.int64)  # stm = 1 (enemy of view_color)
    for i in range(N):
        sq_codes = np.zeros(64, dtype=np.uint8)
        for f in idx_arr[i]:
            f = int(f)
            if f >= 768:
                continue
            plane = f >> 6
            sq = f & 63
            pc = (plane + 1) if plane < 6 else (plane - 6 + 7)
            sq_codes[sq] = pc
        w_all[i], b_all[i] = board_squares_to_halfkp(sq_codes)
    return w_all, b_all, stm


class HalfKPNNUE(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.ft = nn.Embedding(FT_IN + 1, FT_OUT, padding_idx=PAD_IDX)
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.ft.weight[PAD_IDX].zero_()
        self.ft_b = nn.Parameter(torch.zeros(FT_OUT))
        self.l1   = nn.Linear(FT_OUT * 2, L1_DIM)
        self.l2   = nn.Linear(L1_DIM, L2_DIM)
        self.out  = nn.Linear(L2_DIM, 1)
        # Train-time only; Dropout is identity in eval() and has no parameters,
        # so state_dict keys and the exported .bin are unchanged.
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, stm_feats: torch.Tensor, nstm_feats: torch.Tensor) -> torch.Tensor:
        a_stm  = self.ft(stm_feats).sum(dim=1) + self.ft_b
        a_nstm = self.ft(nstm_feats).sum(dim=1) + self.ft_b
        x0 = torch.cat([
            torch.clamp(a_stm, 0.0, 1.0).square(),
            torch.clamp(a_nstm, 0.0, 1.0).square(),
        ], dim=1)
        h1 = self.drop(torch.clamp(self.l1(x0), 0.0, 1.0).square())
        h2 = self.drop(torch.clamp(self.l2(h1), 0.0, 1.0).square())
        return self.out(h2).squeeze(-1)


def export_nnue_bin(model: HalfKPNNUE, out_path: str):
    model.eval()
    with torch.no_grad():
        ft_w  = model.ft.weight[:FT_IN].detach().cpu().float().contiguous().numpy()
        ft_b  = model.ft_b.detach().cpu().float().contiguous().numpy()
        l1_w  = model.l1.weight.detach().cpu().float().contiguous().numpy()
        l1_b  = model.l1.bias.detach().cpu().float().contiguous().numpy()
        l2_w  = model.l2.weight.detach().cpu().float().contiguous().numpy()
        l2_b  = model.l2.bias.detach().cpu().float().contiguous().numpy()
        out_w = model.out.weight.detach().cpu().float().contiguous().numpy().reshape(-1)
        out_b = float(model.out.bias.detach().cpu().float().item())

    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"CDNNUE01")
        f.write(struct.pack("<4If", FT_IN, FT_OUT, L1_DIM, L2_DIM, EVAL_SCALE))
        f.write(ft_w.tobytes())
        f.write(ft_b.tobytes())
        f.write(l1_w.tobytes())
        f.write(l1_b.tobytes())
        f.write(l2_w.tobytes())
        f.write(l2_b.tobytes())
        f.write(out_w.tobytes())
        f.write(struct.pack("<f", out_b))
    os.replace(tmp, out_path)


def load_nnue_bin(path: str) -> HalfKPNNUE:
    """Load a CDNNUE01 file back into a float model (for baseline evaluation)."""
    with open(path, "rb") as f:
        buf = f.read()
    assert buf[:8] == b"CDNNUE01", f"bad magic in {path}"
    ft_in, ft_out, l1, l2, scale = struct.unpack_from("<4If", buf, 8)
    assert (ft_in, ft_out, l1, l2) == (FT_IN, FT_OUT, L1_DIM, L2_DIM), "unexpected .bin dims"
    off = 28
    def rd(shape):
        nonlocal off
        k = int(np.prod(shape))
        a = np.frombuffer(buf, dtype="<f4", count=k, offset=off).reshape(shape).copy()
        off += 4 * k
        return torch.from_numpy(a)
    m = HalfKPNNUE()
    sd = m.state_dict()
    sd["ft.weight"][:FT_IN] = rd((FT_IN, FT_OUT))
    sd["ft.weight"][PAD_IDX] = 0
    sd["ft_b"] = rd((FT_OUT,))
    sd["l1.weight"] = rd((L1_DIM, FT_OUT * 2)); sd["l1.bias"] = rd((L1_DIM,))
    sd["l2.weight"] = rd((L2_DIM, L1_DIM));     sd["l2.bias"] = rd((L2_DIM,))
    sd["out.weight"] = rd((1, L2_DIM));         sd["out.bias"] = rd((1,))
    assert off == len(buf), f"trailing bytes in {path}"
    m.load_state_dict(sd)
    return m


def shard_id_of(fp: str) -> int:
    m = re.search(r"shard_(\d+)\.npz$", os.path.basename(fp))
    return int(m.group(1)) if m else -1


def load_dataset(shards_dir: str, wdl_blend: float):
    files = sorted(glob.glob(os.path.join(shards_dir, "shard_*.npz")))
    if not files:
        raise SystemExit(f"No shards found in {shards_dir}")
    print(f"[nnue] Loading {len(files)} shards for HalfKP extraction...", flush=True)
    stm_list, nstm_list, cp_stm_list, wdl_stm_list, sid_list = [], [], [], [], []
    for fp in files:
        try:
            d = np.load(fp)
            cp_stm  = -d["cp"].astype(np.float32)
            wdl_stm = 1.0 - d["wdl"].astype(np.float32)
            if "board_packed" in d:
                w_f, b_f, stm = unpack_board_packed(d["board_packed"])
            else:
                w_f, b_f, stm = decode_legacy_idx(d["idx"])
        except Exception as e:  # partially written shard etc.
            print(f"[nnue] WARN skipping {fp}: {e}", flush=True)
            continue
        s_f  = np.where(stm[:, None] == 0, w_f, b_f)
        ns_f = np.where(stm[:, None] == 0, b_f, w_f)
        stm_list.append(s_f); nstm_list.append(ns_f)
        cp_stm_list.append(cp_stm); wdl_stm_list.append(wdl_stm)
        sid_list.append(np.full(len(cp_stm), shard_id_of(fp), dtype=np.int64))

    S_all   = torch.from_numpy(np.concatenate(stm_list, axis=0).astype(np.int64))
    NS_all  = torch.from_numpy(np.concatenate(nstm_list, axis=0).astype(np.int64))
    CP_all  = torch.from_numpy(np.concatenate(cp_stm_list, axis=0))
    WDL_all = torch.from_numpy(np.concatenate(wdl_stm_list, axis=0))
    SID_all = np.concatenate(sid_list, axis=0)
    TGT_all = wdl_blend * torch.sigmoid(CP_all / EVAL_SCALE) + (1.0 - wdl_blend) * WDL_all
    return S_all, NS_all, CP_all, TGT_all, SID_all, len(files)


def get_fixed_val_ids(ckpt_dir: str, manifest: str):
    path = manifest or os.path.join(ckpt_dir, "fixed_val_shards.txt")
    if not os.path.exists(path):
        raise SystemExit(f"[nnue] fixed validation manifest missing: {path}")
    ids = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            for tok in line.replace(",", " ").split():
                ids.append(int(tok))
    return sorted(set(ids)), path


@torch.no_grad()
def evaluate(model, S, NS, CP, TGT, idx, device, bs):
    model.eval()
    se, ae, n = 0.0, 0.0, 0
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        lg = model(S[b].to(device), NS[b].to(device))
        se += float(((torch.sigmoid(lg) - TGT[b].to(device)) ** 2).sum())
        ae += float((lg * EVAL_SCALE - CP[b].to(device)).abs().sum())
        n += len(b)
    return se / max(n, 1), ae / max(n, 1)


def read_best(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def write_best(path, rec):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", default="../shards")
    ap.add_argument("--ckpt-dir", default="./checkpoints")
    ap.add_argument("--epochs", type=int, default=40, help="max epochs (early stopping may stop sooner)")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--patience", type=int, default=8, help="early stop after this many epochs without fixed-val improvement")
    ap.add_argument("--min-epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--wdl-blend", type=float, default=0.75)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true", help="OLD behaviour: resume latest_nnue.pt (not recommended)")
    ap.add_argument("--val-manifest", default="")
    ap.add_argument("--eval-only", nargs="*", default=None, help="only score these .bin/.pt models on the fixed val set")
    ap.add_argument("--init-baseline", nargs="*", default=None,
                    help="score these baseline models on the fixed val set and seed fixed_val_best.json with the best one")
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    S_all, NS_all, CP_all, TGT_all, SID_all, n_files = load_dataset(args.shards_dir, args.wdl_blend)
    val_ids, manifest = get_fixed_val_ids(args.ckpt_dir, args.val_manifest)
    is_val = np.isin(SID_all, np.array(val_ids, dtype=np.int64))
    present = sorted(set(SID_all[is_val].tolist()))
    if present != val_ids:
        raise SystemExit(f"[nnue] fixed val shards incomplete: want {val_ids}, present {present}")
    val_idx = torch.from_numpy(np.nonzero(is_val)[0].astype(np.int64))
    tr_idx_np = np.nonzero(~is_val)[0].astype(np.int64)
    n_tr, n_val = len(tr_idx_np), len(val_idx)
    N = len(S_all)
    print(f"[nnue] Device={device} | shards={n_files} | N={N} (train={n_tr}, fixed_val={n_val} from shards {val_ids[0]}..{val_ids[-1]}) | HalfKP 40960->256x2->32->32->1", flush=True)

    best_json = os.path.join(args.ckpt_dir, "fixed_val_best.json")
    bs = args.batch_size

    def load_any(path):
        if path.endswith(".bin"):
            return load_nnue_bin(path)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = HalfKPNNUE()
        m.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        return m

    if args.eval_only is not None:
        for p in args.eval_only:
            m = load_any(p).to(device)
            vmse, vmae = evaluate(m, S_all, NS_all, CP_all, TGT_all, val_idx, device, bs)
            tr_mse, tr_mae = evaluate(m, S_all, NS_all, CP_all, TGT_all, torch.from_numpy(tr_idx_np), device, bs)
            print(f"[eval] {p}: fixed_val_mse={vmse:.5f} fixed_val_mae={vmae:.1f}cp | train_mse={tr_mse:.5f} train_mae={tr_mae:.1f}cp", flush=True)
        return

    if args.init_baseline is not None:
        results = []
        for p in args.init_baseline:
            m = load_any(p).to(device)
            vmse, vmae = evaluate(m, S_all, NS_all, CP_all, TGT_all, val_idx, device, bs)
            results.append((vmse, vmae, p))
            print(f"[baseline] {p}: fixed_val_mse={vmse:.5f} fixed_val_mae={vmae:.1f}cp", flush=True)
        vmse, vmae, p = min(results)
        write_best(best_json, {"val_mse": vmse, "val_mae": vmae, "source": p, "val_shards": val_ids,
                               "n_val": n_val, "time": time.strftime("%F %T %Z")})
        print(f"[baseline] recorded best fixed_val_mse={vmse:.5f} ({p}) -> {best_json}", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = HalfKPNNUE(dropout=args.dropout).to(device)
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (no_decay if p_.ndim < 2 or n_.endswith("bias") or n_ == "ft_b" else decay).append(p_)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    latest_pt = os.path.join(args.ckpt_dir, "latest_nnue.pt")
    best_pt   = os.path.join(args.ckpt_dir, "best_nnue.pt")
    bin_path  = os.path.join(args.ckpt_dir, "chess_nnue.bin")
    cand_pt   = os.path.join(args.ckpt_dir, "candidate_nnue.pt")
    cand_bin  = os.path.join(args.ckpt_dir, "candidate_nnue.bin")
    start_ep  = 0

    if args.resume and os.path.exists(latest_pt):
        ck = torch.load(latest_pt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_ep = ck.get("epoch", 0)
        print(f"[nnue] RESUME from {latest_pt} (ep={start_ep})", flush=True)
    else:
        print(f"[nnue] Fresh init | lr={args.lr} wd={args.weight_decay} dropout={args.dropout} bs={bs} max_epochs={args.epochs} patience={args.patience}", flush=True)

    rec = read_best(best_json)
    best_overall = rec["val_mse"] if rec else float("inf")
    print(f"[nnue] Current best fixed_val_mse={best_overall:.5f}" + (f" ({rec.get('source')})" if rec else ""), flush=True)

    run_best = float("inf")
    run_best_state = None
    run_best_ep = 0
    run_best_mae = float("nan")
    bad = 0
    tr_idx_all = torch.from_numpy(tr_idx_np)
    last_tr = float("nan")
    ep = 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = tr_idx_all[torch.randperm(n_tr)]
        tr_sum, tr_n = 0.0, 0
        for s in range(0, n_tr, bs):
            b = perm[s:s + bs]
            sf = S_all[b].to(device)
            nf = NS_all[b].to(device)
            y  = TGT_all[b].to(device)
            loss = F.mse_loss(torch.sigmoid(model(sf, nf)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                model.ft.weight[PAD_IDX].zero_()
            tr_sum += float(loss.item()) * len(b); tr_n += len(b)
        sched.step()

        va_loss, va_cp = evaluate(model, S_all, NS_all, CP_all, TGT_all, val_idx, device, bs)
        tr_loss = tr_sum / max(tr_n, 1)
        last_tr = tr_loss
        cur_ep = start_ep + ep
        flag = ""
        if va_loss < run_best - 1e-6:
            run_best, run_best_ep, run_best_mae = va_loss, cur_ep, va_cp
            run_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            flag = " *"
        else:
            bad += 1
        print(f"[nnue] ep={cur_ep} | tr_mse={tr_loss:.5f} | val_mse={va_loss:.5f} | val_mae={va_cp:.1f}cp | lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s{flag}", flush=True)
        if ep >= args.min_epochs and bad >= args.patience:
            print(f"[nnue] Early stop at ep={cur_ep} (no fixed-val improvement for {bad} epochs)", flush=True)
            break

    # restore best epoch of this run
    model.load_state_dict(run_best_state)
    model.eval()
    ck = {"epoch": run_best_ep, "best_val": run_best, "val_mae": run_best_mae, "model": model.state_dict(),
          "opt": opt.state_dict(), "fixed_val_shards": val_ids, "fresh": not args.resume}
    torch.save(ck, latest_pt)
    torch.save(ck, cand_pt)
    export_nnue_bin(model, cand_bin)
    # sanity: re-evaluate the exported candidate .bin on the fixed val set
    vmse_bin, vmae_bin = evaluate(load_nnue_bin(cand_bin).to(device), S_all, NS_all, CP_all, TGT_all, val_idx, device, bs)
    print(f"[nnue] Run best ep={run_best_ep}: tr_mse={last_tr:.5f} | fixed_val_mse={run_best:.5f} | fixed_val_mae={run_best_mae:.1f}cp | exported candidate .bin re-eval mse={vmse_bin:.5f} mae={vmae_bin:.1f}cp", flush=True)

    if vmse_bin < best_overall:
        torch.save(ck, best_pt)
        export_nnue_bin(model, bin_path)
        write_best(best_json, {"val_mse": vmse_bin, "val_mae": vmae_bin, "source": f"fresh run best ep={run_best_ep}",
                               "val_shards": val_ids, "n_val": n_val, "n_train": n_tr, "shards": n_files,
                               "time": time.strftime("%F %T %Z")})
        print(f"[nnue] NEW BEST fixed_val_mse={vmse_bin:.5f} < {best_overall:.5f} -> exported {bin_path}", flush=True)
    else:
        print(f"[nnue] Not better than best fixed_val_mse={best_overall:.5f}; kept existing {bin_path} (candidate saved as {cand_bin})", flush=True)


if __name__ == "__main__":
    main()

