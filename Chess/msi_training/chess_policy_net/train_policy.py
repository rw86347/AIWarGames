#!/usr/bin/env python3
"""Continuous GPU trainer for BT-10L-320d Chess Transformer (17.00M params).
- Never wipes weights on new shards: resumes seamlessly from checkpoints/latest_policy.pt
- Mixes large offline Stockfish-labeled Lichess shard pool (/mnt/models/chess_datasets/shards)
  with live DAgger sparring shards (/home/rwilson/chess_policy_net/shards) using rotating
  deck sampling so RAM stays low (~60 MB/round) and the model sees fresh data every round.
- Optimizations: torch.compile + bf16 AMP + fused=True AdamW + pin_memory + num_workers=4 + non_blocking=True
- Batch size 192 x grad_accum 2 (effective bs=384), ~2.0 GiB VRAM (leaves headroom alongside ComfyUI)
- Evaluates on fixed held-out val_fixed.npz (governs best_policy.pt) AND val_lichess.npz
- Periodically runs pure 1-ply no-lookahead match vs Stockfish UCI_LimitStrength to track live Elo!
"""
import argparse, glob, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import chess
import chess.engine

from board_encoding import raw_batch_to_planes, POLICY_DIM
from model import ChessTransformer, select_move_1ply

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


class ShardDataset(Dataset):
    def __init__(self, shard_paths, oversample_newest=0):
        pieces_l, meta_l, fm_l, mv_idx_l, mv_prob_l, wdl_l, cp_l, tac_l = [], [], [], [], [], [], [], []
        n_total = len(shard_paths)
        for i, p in enumerate(shard_paths):
            try:
                d = np.load(p)
                reps = 2 if (oversample_newest > 0 and i >= n_total - oversample_newest) else 1
                for _ in range(reps):
                    pieces_l.append(d["pieces"])
                    meta_l.append(d["meta"])
                    fm_l.append(d["fullmove"])
                    mv_idx_l.append(d["mv_idx"])
                    mv_prob_l.append(d["mv_prob"])
                    wdl_l.append(d["wdl"])
                    cp_l.append(d["cp"])
                    tac_l.append(d["is_tactical"])
            except Exception as e:
                print(f"[train] WARN skipped unreadable shard {p}: {e}", flush=True)
        self.pieces = np.concatenate(pieces_l, axis=0)
        self.meta = np.concatenate(meta_l, axis=0)
        self.fullmove = np.concatenate(fm_l, axis=0)
        self.mv_idx = np.concatenate(mv_idx_l, axis=0)
        self.mv_prob = np.concatenate(mv_prob_l, axis=0)
        self.wdl = np.concatenate(wdl_l, axis=0)
        self.cp = np.concatenate(cp_l, axis=0)
        self.tac = np.concatenate(tac_l, axis=0)

    def __len__(self):
        return self.pieces.shape[0]

    def __getitem__(self, idx):
        p = self.pieces[idx:idx+1]
        m = self.meta[idx:idx+1]
        fm = self.fullmove[idx:idx+1]
        x = raw_batch_to_planes(p, m, fm)[0]
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.mv_idx[idx].astype(np.int64)),
            torch.from_numpy(self.mv_prob[idx].astype(np.float32)),
            torch.from_numpy(self.wdl[idx].astype(np.float32)),
            torch.tensor(float(self.cp[idx]), dtype=torch.float32),
            torch.tensor(int(self.fullmove[idx]), dtype=torch.int32),
        )


def compute_losses(pol_logits, wdl_logits, cp_pred, mv_idx, mv_prob, wdl_tgt, cp_tgt):
    log_p = F.log_softmax(pol_logits.float(), dim=-1)
    safe_idx = mv_idx.clamp(min=0)
    valid = (mv_idx >= 0).float()
    gathered = log_p.gather(1, safe_idx)
    probs = mv_prob * valid
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    pol_loss = -(probs * gathered).sum(dim=-1).mean()

    wdl_log_p = F.log_softmax(wdl_logits.float(), dim=-1)
    wdl_loss = -(wdl_tgt * wdl_log_p).sum(dim=-1).mean()

    cp_t = torch.tanh(cp_tgt / 400.0)
    cp_loss = F.mse_loss(torch.tanh(cp_pred.float()), cp_t)

    total = pol_loss + 0.5 * wdl_loss + 0.5 * cp_loss
    return total, pol_loss, wdl_loss, cp_loss


@torch.no_grad()
def evaluate_val(model, val_loader, device):
    model.eval()
    tot_loss = tot_pol = tot_wdl = tot_cp = 0.0
    tot_top1 = tot_top3 = 0
    tot_cp_mae = 0.0
    n = 0
    bucket_hits = {m: [0, 0] for m in (5, 10, 20, 30, 40)}

    for x, mv_idx, mv_prob, wdl_tgt, cp_tgt, fm in val_loader:
        x = x.to(device, non_blocking=True)
        mv_idx = mv_idx.to(device, non_blocking=True)
        mv_prob = mv_prob.to(device, non_blocking=True)
        wdl_tgt = wdl_tgt.to(device, non_blocking=True)
        cp_tgt = cp_tgt.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pol, wdl, cp = model(x)
        loss, pl, wl, cl = compute_losses(pol, wdl, cp, mv_idx, mv_prob, wdl_tgt, cp_tgt)
        bs = x.shape[0]
        tot_loss += loss.item() * bs
        tot_pol += pl.item() * bs
        tot_wdl += wl.item() * bs
        tot_cp += cl.item() * bs

        best_idx = mv_idx[:, 0]
        top3 = pol.topk(3, dim=-1).indices
        hit1 = (top3[:, 0] == best_idx)
        hit3 = (top3 == best_idx.unsqueeze(1)).any(dim=-1)
        tot_top1 += hit1.sum().item()
        tot_top3 += hit3.sum().item()

        pred_cp = torch.atanh(torch.tanh(cp.float()).clamp(-0.999, 0.999)) * 400.0
        tot_cp_mae += (pred_cp - cp_tgt.clamp(-1000, 1000)).abs().sum().item()
        n += bs

        fm_np = fm.numpy()
        h1_np = hit1.cpu().numpy()
        for m in bucket_hits:
            mask = np.abs(fm_np - m) <= 3
            if mask.any():
                bucket_hits[m][0] += int(h1_np[mask].sum())
                bucket_hits[m][1] += int(mask.sum())

    model.train()
    b_acc = {f"m{m}": round(100.0 * v[0] / max(1, v[1]), 1) for m, v in bucket_hits.items()}
    return {
        "val_loss": tot_loss / n,
        "val_pol_ce": tot_pol / n,
        "val_wdl_ce": tot_wdl / n,
        "val_cp_mse": tot_cp / n,
        "val_top1": 100.0 * tot_top1 / n,
        "val_top3": 100.0 * tot_top3 / n,
        "val_cp_mae": tot_cp_mae / n,
        "buckets_top1": b_acc,
    }


def eval_1ply_vs_sf(raw_model, device, elo=1320, games=6):
    """Quick pure 1-ply no-lookahead match vs Stockfish UCI_LimitStrength."""
    raw_model.eval()
    sf = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": elo})
    wins = draws = losses = 0
    try:
        for g in range(games):
            board = chess.Board()
            net_white = (g % 2 == 0)
            for _ in range(160):
                if board.is_game_over(claim_draw=True):
                    break
                if (board.turn == chess.WHITE) == net_white:
                    mv, _, _, _ = select_move_1ply(raw_model, board, device, temperature=0.0)
                else:
                    mv = sf.play(board, chess.engine.Limit(time=0.05)).move
                board.push(mv)
            res = board.result(claim_draw=True)
            if res == "1-0":
                if net_white: wins += 1
                else: losses += 1
            elif res == "0-1":
                if net_white: losses += 1
                else: wins += 1
            else:
                draws += 1
    finally:
        sf.quit()
        raw_model.train()
    return wins, draws, losses


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_lr(step, warmup=400, base_lr=6e-4, min_lr=6e-5, period=50000):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = ((step - warmup) % period) / period
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", default="/home/rwilson/chess_policy_net/shards")
    ap.add_argument("--offline-dir", default="/mnt/models/chess_datasets/shards")
    ap.add_argument("--val-path", default="/home/rwilson/chess_policy_net/val_fixed.npz")
    ap.add_argument("--val-lichess-path", default="/home/rwilson/chess_policy_net/val_lichess.npz")
    ap.add_argument("--ckpt-dir", default="/home/rwilson/chess_policy_net/checkpoints")
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-shards-in-ram", type=int, default=350)
    ap.add_argument("--offline-shards-per-round", type=int, default=10)
    ap.add_argument("--dagger-shards-per-round", type=int, default=28)
    ap.add_argument("--dagger-newest-keep", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda")

    while not os.path.exists(args.val_path) or len(glob.glob(os.path.join(args.shards_dir, "shard_*.npz"))) < 2:
        n_sh = len(glob.glob(os.path.join(args.shards_dir, "shard_*.npz")))
        print(f"[train] Waiting for bootstrap shards (val={os.path.exists(args.val_path)}, train_shards={n_sh}/2)...", flush=True)
        time.sleep(10)

    val_ds = ShardDataset([args.val_path])
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    val_lic_loader = None
    val_lic_n = 0
    if args.val_lichess_path and os.path.exists(args.val_lichess_path):
        val_lic_ds = ShardDataset([args.val_lichess_path])
        val_lic_n = len(val_lic_ds)
        val_lic_loader = DataLoader(val_lic_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    raw_model = ChessTransformer(n_layers=10, d_model=320, n_heads=8).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=True)
    latest_path = os.path.join(args.ckpt_dir, "latest_policy.pt")
    best_path = os.path.join(args.ckpt_dir, "best_policy.pt")
    metrics_path = os.path.join(args.ckpt_dir, "best_metrics.json")

    global_step = 0
    round_num = 0
    best_val_loss = float("inf")

    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        raw_model.load_state_dict(sd, strict=True)
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        global_step = ckpt.get("step", 0)
        round_num = ckpt.get("round", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"[train] RESUMED from {latest_path} | step={global_step} round={round_num} best_val_loss={best_val_loss:.4f}", flush=True)
    else:
        print(f"[train] FRESH INIT BT-10L-320d | params={n_params:,} ({n_params/1e6:.2f}M) | bs={args.batch_size}x{args.grad_accum}={args.batch_size*args.grad_accum} | bf16+fusedAdamW", flush=True)

    model = raw_model if args.no_compile else torch.compile(raw_model)
    print(f"[train] Compiled={not args.no_compile} | fixed_val={len(val_ds)} pos | lichess_val={val_lic_n} pos", flush=True)

    # Shuffled deck for rotating through all offline shards without premature repeats
    offline_deck = []
    offline_seen_set = set()
    offline_pass = 0

    while True:
        dagger_shards = sorted(glob.glob(os.path.join(args.shards_dir, "shard_*.npz")))
        offline_shards = sorted(glob.glob(os.path.join(args.offline_dir, "lichess_*.npz"))) if args.offline_dir and os.path.isdir(args.offline_dir) else []

        if not dagger_shards and not offline_shards:
            time.sleep(10)
            continue

        chosen_offline = []
        if offline_shards and args.offline_shards_per_round > 0:
            # Add any newly converted offline shards directly into the deck
            new_off = [p for p in offline_shards if p not in offline_seen_set]
            if new_off:
                random.shuffle(new_off)
                offline_deck.extend(new_off)
                offline_seen_set.update(new_off)
            if len(offline_deck) < args.offline_shards_per_round:
                # Start a fresh shuffled pass over the full offline pool
                offline_pass += 1
                fresh = list(offline_shards)
                random.shuffle(fresh)
                offline_deck.extend(fresh)
                offline_seen_set = set(offline_shards)
            k_off = min(args.offline_shards_per_round, len(offline_deck))
            chosen_offline = offline_deck[:k_off]
            del offline_deck[:k_off]

            # Balanced DAgger mix: newest shards + random older shards
            k_dag = min(args.dagger_shards_per_round, len(dagger_shards))
            k_new = min(args.dagger_newest_keep, k_dag)
            recent_dag = dagger_shards[-k_new:] if k_new > 0 else []
            older_pool = dagger_shards[:-k_new] if k_new > 0 else dagger_shards
            older_dag = random.sample(older_pool, min(k_dag - k_new, len(older_pool)))
            chosen_dagger = sorted(older_dag + recent_dag)
            chosen = chosen_offline + chosen_dagger
            oversample = 0
        else:
            # Fallback to original live-only behavior if no offline shards exist
            if len(dagger_shards) > args.max_shards_in_ram:
                recent = dagger_shards[-150:]
                older = random.sample(dagger_shards[:-150], args.max_shards_in_ram - 150)
                chosen = sorted(older + recent)
            else:
                chosen = dagger_shards
            chosen_dagger = chosen
            oversample = min(4, max(0, len(chosen) - 4))

        ds = ShardDataset(chosen, oversample_newest=oversample)
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers, pin_memory=True, persistent_workers=False,
        )

        round_num += 1
        model.train()
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        tr_loss = tr_pol = tr_wdl = tr_cp = 0.0
        n_batches = 0
        micro = 0

        for x, mv_idx, mv_prob, wdl_tgt, cp_tgt, _ in loader:
            x = x.to(device, non_blocking=True)
            mv_idx = mv_idx.to(device, non_blocking=True)
            mv_prob = mv_prob.to(device, non_blocking=True)
            wdl_tgt = wdl_tgt.to(device, non_blocking=True)
            cp_tgt = cp_tgt.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pol, wdl, cp = model(x)
                loss, pl, wl, cl = compute_losses(pol, wdl, cp, mv_idx, mv_prob, wdl_tgt, cp_tgt)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            micro += 1
            if micro % args.grad_accum == 0:
                lr = get_lr(global_step, base_lr=args.lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

            tr_loss += loss.item()
            tr_pol += pl.item()
            tr_wdl += wl.item()
            tr_cp += cl.item()
            n_batches += 1

        if micro % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1

        torch.cuda.synchronize()
        dt = max(1e-3, time.perf_counter() - t0)
        pos_s = (n_batches * args.batch_size) / dt
        vram_res = torch.cuda.max_memory_reserved() / (1024 * 1024)

        val_m = evaluate_val(model, val_loader, device)
        lic_m = evaluate_val(model, val_lic_loader, device) if val_lic_loader is not None else None

        is_best = val_m["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_m["val_loss"]

        state = {
            "cfg": raw_model.cfg,
            "model": raw_model.state_dict(),
            "opt": opt.state_dict(),
            "step": global_step,
            "round": round_num,
            "shards": len(dagger_shards),
            "offline_shards": len(offline_shards),
            "best_val_loss": best_val_loss,
            "val_metrics": val_m,
            "val_lichess_metrics": lic_m,
            "time_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }
        atomic_save(state, latest_path)
        if is_best:
            atomic_save(state, best_path)
            best_rec = {
                "step": global_step, "round": round_num,
                "shards": len(dagger_shards), "offline_shards": len(offline_shards),
                "best_val_loss": best_val_loss, **val_m,
                "time_utc": state["time_utc"],
            }
            if lic_m is not None:
                best_rec["val_lichess"] = lic_m
            with open(metrics_path, "w") as f:
                json.dump(best_rec, f, indent=2)

        star = " *BEST*" if is_best else ""
        lic_str = (
            f" | lic: val={lic_m['val_loss']:.3f} top1={lic_m['val_top1']:.1f}% "
            f"top3={lic_m['val_top3']:.1f}% cp={lic_m['val_cp_mae']:.0f}cp"
            if lic_m is not None else ""
        )
        print(
            f"[train] r={round_num:03d} step={global_step:06d} mix={len(chosen_offline)}off/{len(offline_shards)}+{len(chosen_dagger)}dag/{len(dagger_shards)} ({len(ds)} pos) | "
            f"{pos_s:6.0f} pos/s | vram={vram_res:.0f}MiB | "
            f"tr={tr_loss/max(1,n_batches):.3f} (pol={tr_pol/max(1,n_batches):.3f}) | "
            f"val={val_m['val_loss']:.3f} pol_ce={val_m['val_pol_ce']:.3f} "
            f"top1={val_m['val_top1']:.1f}% top3={val_m['val_top3']:.1f}% cp_mae={val_m['val_cp_mae']:.0f}cp"
            f"{lic_str} | depth_top1={val_m['buckets_top1']}{star}",
            flush=True,
        )

        # Periodic 1-ply no-lookahead Elo probe every 15 rounds (once >= 500 steps)
        if round_num % 15 == 0 and global_step >= 500:
            probe_elo = 1320 if val_m["val_top1"] < 35 else (1600 if val_m["val_top1"] < 45 else 1900)
            w, d, l = eval_1ply_vs_sf(raw_model, device, elo=probe_elo, games=6)
            print(f"[probe] 1-ply (NO lookahead) vs SF-{probe_elo}: +{w} ={d} -{l}", flush=True)

        if len(dagger_shards) < 10 and not offline_shards:
            time.sleep(8)


if __name__ == "__main__":
    main()
