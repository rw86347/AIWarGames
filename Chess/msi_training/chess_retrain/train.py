#!/usr/bin/env python3
"""
Resumable PyTorch trainer for Chess Duel neural evaluator (773 -> 512 SCReLU -> 32 SCReLU -> 1).
Auto-selects CUDA (MSI RTX 4090) > MPS (Apple M1) > CPU.
Exports chess_weights.candidate.json directly compatible with ChessDuelShim.c.
"""
import argparse
import csv
import glob
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NET_IN     = 773
PAD_IDX    = 773
EVAL_SCALE = 400.0  # centipawns per raw logit unit


class ChessNet(nn.Module):
    def __init__(self, hidden1: int = 512, hidden2: int = 32):
        super().__init__()
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        # Row 773 is padding (always zeroed via mask)
        self.w1 = nn.Parameter(torch.empty(NET_IN, hidden1))
        self.b1 = nn.Parameter(torch.zeros(hidden1))
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        self.w1.data *= 0.25

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: [B, 38] int64 with PAD_IDX=773 for empty slots
        zero_row = torch.zeros((1, self.hidden1), device=self.w1.device, dtype=self.w1.dtype)
        w1_pad = torch.cat([self.w1, zero_row], dim=0)
        h1 = F.embedding(idx, w1_pad).sum(dim=1) + self.b1
        h1 = torch.clamp(h1, 0.0, 1.0).square()  # SCReLU
        h2 = self.fc2(h1)
        h2 = torch.clamp(h2, 0.0, 1.0).square()  # SCReLU
        out = self.fc3(h2).squeeze(-1)
        return out


def export_json(model: ChessNet, out_path: str, positions_trained: int):
    model.eval()
    with torch.no_grad():
        # ChessDuelShim.c expects w1 in neuron-major [hidden1, 773]
        w1_nm = model.w1.detach().cpu().float().t().contiguous().view(-1).tolist()
        b1    = model.b1.detach().cpu().float().contiguous().view(-1).tolist()
        w2    = model.fc2.weight.detach().cpu().float().contiguous().view(-1).tolist()
        b2    = model.fc2.bias.detach().cpu().float().contiguous().view(-1).tolist()
        w3    = model.fc3.weight.detach().cpu().float().contiguous().view(-1).tolist()
        b3    = [float(model.fc3.bias.detach().cpu().float().item())]

    net_block = {
        "w1": [round(x, 7) for x in w1_nm],
        "b1": [round(x, 7) for x in b1],
        "w2": [round(x, 7) for x in w2],
        "b2": [round(x, 7) for x in b2],
        "w3": [round(x, 7) for x in w3],
        "b3": [round(x, 7) for x in b3],
    }
    payload = {
        "format_version": 1,
        "program": "chess_wargames",
        "architecture": {
            "type": "afterstate_value_mlp",
            "inputs": NET_IN,
            "hidden": model.hidden1,
            "hidden2": model.hidden2,
            "outputs": 1,
            "activation": "screlu",
            "output_activation": "linear",
            "eval_scale": EVAL_SCALE,
            "encoding": "12x64 side-to-move piece planes + 4 castling + 1 ep",
        },
        "games_trained": int(positions_trained // 40),
        "positions_trained": int(positions_trained),
        "net_white": net_block,
        "net_black": net_block,
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, out_path)


def load_all_shards(shards_dir: str):
    files = sorted(glob.glob(os.path.join(shards_dir, "shard_*.npz")))
    if not files:
        return None, None, None, 0
    idxs, cps, wdls = [], [], []
    for fp in files:
        try:
            d = np.load(fp)
            idxs.append(d["idx"])
            cps.append(d["cp"])
            wdls.append(d["wdl"])
        except Exception as e:
            print(f"[train] Skipping unreadable shard {fp}: {e}", flush=True)
    if not idxs:
        return None, None, None, 0
    return (
        np.concatenate(idxs, axis=0),
        np.concatenate(cps, axis=0),
        np.concatenate(wdls, axis=0),
        len(files),
    )


def select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    try:
        os.nice(15)
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", default="/Users/rwilson/Dropbox/dev/chess_retrain/shards")
    ap.add_argument("--ckpt-dir", default="/Users/rwilson/Dropbox/dev/chess_retrain/checkpoints")
    ap.add_argument("--hidden1", type=int, default=512)
    ap.add_argument("--hidden2", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wdl-blend", type=float, default=0.75, help="weight on Stockfish cp vs game result")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = select_device(args.device)

    idx_np, cp_np, wdl_np, n_shards = load_all_shards(args.shards_dir)
    if idx_np is None or len(idx_np) < 2000:
        n = 0 if idx_np is None else len(idx_np)
        print(f"[train] Waiting for more positions (currently {n}, need >= 2000).", flush=True)
        return

    N = len(idx_np)
    # Deterministic 5% validation split (last 5% of positions, capped at 50k)
    n_val = min(50000, max(500, N // 20))
    n_tr = N - n_val

    tr_idx = torch.from_numpy(idx_np[:n_tr].astype(np.int64))
    tr_cp  = torch.from_numpy(cp_np[:n_tr].astype(np.float32))
    tr_wdl = torch.from_numpy(wdl_np[:n_tr].astype(np.float32))

    va_idx = torch.from_numpy(idx_np[n_tr:].astype(np.int64))
    va_cp  = torch.from_numpy(cp_np[n_tr:].astype(np.float32))
    va_wdl = torch.from_numpy(wdl_np[n_tr:].astype(np.float32))

    model = ChessNet(args.hidden1, args.hidden2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    latest_pt = os.path.join(args.ckpt_dir, "latest.pt")
    best_pt   = os.path.join(args.ckpt_dir, "best.pt")
    cand_json = os.path.join(args.ckpt_dir, "chess_weights.candidate.json")
    metrics_csv = os.path.join(args.ckpt_dir, "train_metrics.csv")

    start_epoch = 0
    best_val = float("inf")
    if os.path.exists(latest_pt):
        ck = torch.load(latest_pt, map_location=device, weights_only=False)
        if ck.get("hidden1") == args.hidden1 and ck.get("hidden2") == args.hidden2:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start_epoch = ck.get("epoch", 0)
            best_val = ck.get("best_val", float("inf"))
            print(f"[train] Resumed from {latest_pt} (epoch={start_epoch}, best_val={best_val:.5f})", flush=True)

    print(f"[train] Device={device} | shards={n_shards} | train={n_tr} | val={n_val} | epochs=+{args.epochs}", flush=True)

    # Precompute blended WDL targets: alpha * sigmoid(cp/400) + (1-alpha) * game_wdl
    tr_tgt = args.wdl_blend * torch.sigmoid(tr_cp / EVAL_SCALE) + (1.0 - args.wdl_blend) * tr_wdl
    va_tgt = args.wdl_blend * torch.sigmoid(va_cp / EVAL_SCALE) + (1.0 - args.wdl_blend) * va_wdl

    bs = args.batch_size
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        tr_batches = 0
        for s in range(0, n_tr, bs):
            b = perm[s:s+bs]
            x = tr_idx[b].to(device)
            y = tr_tgt[b].to(device)
            pred = torch.sigmoid(model(x))
            loss = F.mse_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_batches += 1

        model.eval()
        va_loss_sum = 0.0
        va_cp_mae_sum = 0.0
        va_batches = 0
        with torch.no_grad():
            for s in range(0, n_val, bs):
                x = va_idx[s:s+bs].to(device)
                y = va_tgt[s:s+bs].to(device)
                cp_ref = va_cp[s:s+bs].to(device)
                logits = model(x)
                pred = torch.sigmoid(logits)
                va_loss_sum += float(F.mse_loss(pred, y).item())
                va_cp_mae_sum += float((logits * EVAL_SCALE - cp_ref).abs().mean().item())
                va_batches += 1

        tr_loss = tr_loss_sum / max(tr_batches, 1)
        va_loss = va_loss_sum / max(va_batches, 1)
        va_mae  = va_cp_mae_sum / max(va_batches, 1)
        cur_ep = start_epoch + ep
        dt = time.time() - t0
        print(f"[train] ep={cur_ep} | N={N} | tr_mse={tr_loss:.5f} | val_mse={va_loss:.5f} | val_mae={va_mae:.1f}cp | {dt:.1f}s", flush=True)

        write_hdr = not os.path.exists(metrics_csv)
        with open(metrics_csv, "a", newline="") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["timestamp", "epoch", "positions", "tr_mse", "val_mse", "val_mae_cp", "sec"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), cur_ep, N, f"{tr_loss:.6f}", f"{va_loss:.6f}", f"{va_mae:.2f}", f"{dt:.2f}"])

        ckpt_obj = {
            "epoch": cur_ep,
            "positions": N,
            "hidden1": args.hidden1,
            "hidden2": args.hidden2,
            "best_val": min(best_val, va_loss),
            "model": model.state_dict(),
            "opt": opt.state_dict(),
        }
        torch.save(ckpt_obj, latest_pt)
        if va_loss < best_val:
            best_val = va_loss
            torch.save(ckpt_obj, best_pt)
            export_json(model, cand_json, N)
            print(f"[train] New best val_mse={best_val:.5f} -> exported {cand_json}", flush=True)

    # Always ensure candidate JSON exists on first run
    if not os.path.exists(cand_json):
        export_json(model, cand_json, N)


if __name__ == "__main__":
    main()
