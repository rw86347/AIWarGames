#!/usr/bin/env python3
"""Multi-worker architecture-independent policy+value data generator with:
  - Explicit move-depth curriculum (5, 10, 20, 30, 40, 50, 60+ full moves)
  - MultiPV=5 Stockfish 17.1 lookahead labeling (soft policy + WDL + cp)
  - Challenging opponents: Stockfish-vs-Stockfish + Stockfish-vs-HalfKP-NNUE (lookahead)
  - Live DAgger ("present vs time-traveler") sparring: our 1-ply Transformer vs
    lookahead Stockfish / HalfKP NNUE once latest_policy.pt exists!
"""
import argparse, math, multiprocessing as mp, os, random, signal, subprocess, sys, time
import numpy as np
import chess
import chess.engine

from board_encoding import board_to_raw, move_to_idx

STOCKFISH_PATH = "/usr/games/stockfish"
HALFKP_CLI = "/home/rwilson/chess_retrain/bench/bench_cli"
HALFKP_BIN = "/home/rwilson/chess_retrain/nnue_halfkp/checkpoints/chess_nnue.bin"

OPENINGS = [
    [],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],                 # Ruy Lopez
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4"], # Sicilian Najdorf/Open
    ["e2e4", "e7e6", "d2d4", "d7d5"],                         # French
    ["e2e4", "c7c6", "d2d4", "d7d5"],                         # Caro-Kann
    ["d2d4", "d7d5", "c2c4", "e7e6"],                         # QGD
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],         # King's Indian
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"],         # Queen's Indian
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],         # Nimzo-Indian
    ["c2c4", "e7e5", "b1c3", "g8f6"],                         # English
    ["e2e4", "e7e5", "f2f4"],                                 # King's Gambit (sharp!)
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4"], # Sveshnikov/Classical
    ["d2d4", "d7d5", "c2c4", "d5c4"],                         # QGA
    ["e2e4", "e7e5", "g1f3", "g8f6"],                         # Petrov
    ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"],         # Pirc
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"],         # Grunfeld
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],         # Italian
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"],         # Scotch
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2"],                 # Reti
    ["e2e4", "d7d5", "e4d5", "d8d5"],                         # Scandinavian
]

TARGET_MOVE_BUCKETS = (5, 10, 20, 30, 40, 50, 60)


def is_target_move_depth(fullmove: int) -> bool:
    for m in TARGET_MOVE_BUCKETS:
        if abs(fullmove - m) <= 1:
            return True
    return fullmove >= 60 and (fullmove % 5 == 0)


def score_to_cp(score: chess.engine.PovScore, turn: bool) -> int:
    s = score.pov(turn)
    if s.is_mate():
        m = s.mate()
        if m is None:
            return 0
        return 10000 - min(abs(m), 99) * 10 if m > 0 else -10000 + min(abs(m), 99) * 10
    cp = s.score()
    if cp is None:
        return 0
    return max(-15000, min(15000, int(cp)))


def cp_to_wdl(cp: int):
    # Calibrated logistic WDL approximation when engine WDL isn't returned
    p_win = 1.0 / (1.0 + math.exp(-cp / 160.0))
    draw = max(0.02, 0.45 * math.exp(-((cp / 220.0) ** 2)))
    w = p_win * (1.0 - draw)
    l = (1.0 - p_win) * (1.0 - draw)
    s = w + draw + l
    return (w / s, draw / s, l / s)


def multipv_to_soft_probs(cps, temp=55.0):
    # Soft distribution over MultiPV moves + sharp boost to best move
    arr = np.array(cps, dtype=np.float64)
    best = arr[0]
    diff = np.clip(arr - best, -800.0, 0.0)
    ex = np.exp(diff / temp)
    probs = ex / ex.sum()
    # Blend 0.35 one-hot on best move + 0.65 soft MultiPV so top-1 is sharp & runner-ups teach nuance
    probs = 0.65 * probs
    probs[0] += 0.35
    return probs.astype(np.float16)


class HalfKPEngine:
    def __init__(self, cli_path=HALFKP_CLI, bin_path=HALFKP_BIN, movetime_ms=100):
        self.movetime_ms = movetime_ms
        self.ok = os.path.exists(cli_path) and os.path.exists(bin_path)
        self.p = None
        if self.ok:
            try:
                self.p = subprocess.Popen(
                    [cli_path, bin_path],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, bufsize=1,
                )
            except Exception:
                self.ok = False

    def best_move(self, board: chess.Board):
        if not self.ok or self.p is None or self.p.poll() is not None:
            return None
        try:
            self.p.stdin.write(f"go fen {board.fen()} movetime {self.movetime_ms}\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "bestmove":
                mv = chess.Move.from_uci(parts[1])
                if mv in board.legal_moves:
                    return mv
        except Exception:
            self.ok = False
        return None

    def close(self):
        if self.p is not None:
            try:
                self.p.terminate()
                self.p.wait(timeout=2)
            except Exception:
                pass


def load_policy_model_cpu(ckpt_path: str):
    import torch
    from model import ChessTransformer
    torch.set_num_threads(1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg", {"n_layers": 10, "d_model": 320, "n_heads": 8})
    m = ChessTransformer(n_layers=cfg["n_layers"], d_model=cfg["d_model"], n_heads=cfg["n_heads"])
    sd = ckpt["model"]
    # Strip _orig_mod. prefix if saved from torch.compile
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def label_position(sf_engine, board: chess.Board, depth: int, multipv: int = 5):
    infos = sf_engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
    if not isinstance(infos, list):
        infos = [infos]
    turn = board.turn
    mv_idx = np.full(5, -1, dtype=np.int16)
    mv_cp = np.zeros(5, dtype=np.int16)
    valid_cps = []
    best_mv = None
    root_wdl = None
    for i, info in enumerate(infos[:5]):
        pv = info.get("pv")
        if not pv:
            continue
        mv = pv[0]
        if mv not in board.legal_moves:
            continue
        cp = score_to_cp(info["score"], turn)
        mv_idx[i] = move_to_idx(mv, turn)
        mv_cp[i] = cp
        valid_cps.append(cp)
        if i == 0:
            best_mv = mv
            if "wdl" in info and info["wdl"] is not None:
                w = info["wdl"].pov(turn)
                tot = max(1, w.wins + w.draws + w.losses)
                root_wdl = (w.wins / tot, w.draws / tot, w.losses / tot)
            else:
                root_wdl = cp_to_wdl(cp)
    if best_mv is None or not valid_cps:
        return None
    mv_prob = np.zeros(5, dtype=np.float16)
    mv_prob[:len(valid_cps)] = multipv_to_soft_probs(valid_cps)
    wdl_arr = np.array(root_wdl, dtype=np.float16)
    is_tac = int(board.is_check() or board.is_capture(best_mv) or (best_mv.promotion is not None))
    if len(valid_cps) >= 2 and (valid_cps[0] - valid_cps[1]) >= 120:
        is_tac = 1  # Only-move / tactical criticality
    pieces, meta, fm = board_to_raw(board)
    return (pieces, meta, fm, is_tac, mv_idx, mv_cp, mv_prob, wdl_arr, int(valid_cps[0]), best_mv)


def worker_loop(worker_id: int, out_q: mp.Queue, stop_ev: mp.Event, args):
    rng = random.Random(int(time.time() * 1000) + worker_id * 9973)
    np.random.seed((int(time.time()) + worker_id * 131) & 0xFFFFFFFF)

    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    sf.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    halfkp = HalfKPEngine(movetime_ms=args.halfkp_ms)

    policy_model = None
    policy_mtime = 0.0
    last_ckpt_check = 0.0
    ckpt_path = os.path.join(args.ckpt_dir, "latest_policy.pt")

    try:
        from model import select_move_1ply
        import torch
        torch.set_num_threads(1)
        cpu_dev = torch.device("cpu")
    except Exception:
        select_move_1ply = None
        cpu_dev = None

    games_played = 0
    try:
        while not stop_ev.is_set():
            # Periodically check for updated latest_policy.pt for live DAgger sparring
            now = time.time()
            if select_move_1ply is not None and (now - last_ckpt_check) > 60.0:
                last_ckpt_check = now
                if os.path.exists(ckpt_path):
                    mt = os.path.getmtime(ckpt_path)
                    if mt > policy_mtime + 1.0:
                        try:
                            policy_model = load_policy_model_cpu(ckpt_path)
                            policy_mtime = mt
                        except Exception:
                            pass

            # Choose game mode
            r = rng.random()
            if policy_model is not None and r < args.dagger_ratio:
                # DAgger "present vs time-traveler": 1-ply Transformer vs lookahead SF or HalfKP
                use_halfkp = halfkp.ok and (rng.random() < 0.45)
                mode = 3 if use_halfkp else 2
                net_color = chess.WHITE if (games_played % 2 == 0) else chess.BLACK
            elif halfkp.ok and r < (args.dagger_ratio + 0.30 if policy_model is not None else 0.35):
                mode = 1  # SF vs HalfKP NNUE (lookahead)
                net_color = chess.WHITE if (games_played % 2 == 0) else chess.BLACK
            else:
                mode = 0  # SF vs SF (lookahead)
                net_color = chess.WHITE

            board = chess.Board()
            # Diverse opening book + 2-6 random legal plies for broad coverage
            book = rng.choice(OPENINGS)
            for uci in book:
                mv = chess.Move.from_uci(uci)
                if mv in board.legal_moves:
                    board.push(mv)
            extra_rand = rng.randint(1, 5)
            for _ in range(extra_rand):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))

            # For some games, fast-forward with quick SF moves to hit deeper move buckets (20, 30, 40+)
            # while keeping fullmove 5 and 10 heavily represented too!
            fast_fwd_target = rng.choice([0, 0, 5, 10, 20, 30, 40])
            while not board.is_game_over() and board.fullmove_number < fast_fwd_target:
                res = sf.play(board, chess.engine.Limit(depth=6))
                if res.move is None:
                    break
                board.push(res.move)

            max_plies = rng.randint(90, 160)
            for _ in range(max_plies):
                if stop_ev.is_set() or board.is_game_over(claim_draw=True):
                    break

                fm = board.fullmove_number
                in_bucket = is_target_move_depth(fm)
                is_dagger_turn = (mode in (2, 3)) and (board.turn == net_color)

                # Decide whether to label this position with MultiPV=5 Stockfish
                should_label = False
                if is_dagger_turn:
                    # In DAgger sparring, label ~85% of our 1-ply net's turns (100% in target buckets)
                    should_label = in_bucket or (rng.random() < 0.85)
                elif in_bucket:
                    should_label = True
                elif board.is_check() or rng.random() < 0.45:
                    should_label = True

                best_sf_move = None
                if should_label:
                    lbl = label_position(sf, board, depth=args.label_depth, multipv=5)
                    if lbl is not None:
                        pieces, meta, fm_val, is_tac, mv_idx, mv_cp, mv_prob, wdl_arr, root_cp, best_sf_move = lbl
                        # If DAgger turn, check if 1-ply net blunders -> flag tactical & emit!
                        net_mv = None
                        if is_dagger_turn and policy_model is not None:
                            net_mv, _, _, _ = select_move_1ply(policy_model, board, cpu_dev, temperature=0.15 if fm < 8 else 0.0)
                            net_idx = move_to_idx(net_mv, board.turn)
                            if net_idx != mv_idx[0]:
                                is_tac = 1  # Net disagreed with Stockfish lookahead -> high-value trap!
                        out_q.put((pieces, meta, fm_val, mode, is_tac, mv_idx, mv_cp, mv_prob, wdl_arr, root_cp))

                        # Advance the game using the appropriate player's move
                        if mode in (2, 3):
                            if board.turn == net_color and net_mv is not None:
                                move_to_play = net_mv
                            elif mode == 3 and board.turn != net_color:
                                move_to_play = halfkp.best_move(board) or best_sf_move
                            else:
                                move_to_play = best_sf_move
                        elif mode == 1 and board.turn == net_color:
                            move_to_play = halfkp.best_move(board) or best_sf_move
                        else:
                            # SF vs SF: pick top move 80% of time, 2nd move 20% for variety
                            if rng.random() < 0.20 and mv_idx[1] >= 0 and (mv_cp[0] - mv_cp[1]) < 80:
                                from board_encoding import idx_to_move
                                alt = idx_to_move(int(mv_idx[1]), board.turn, board)
                                move_to_play = alt if alt in board.legal_moves else best_sf_move
                            else:
                                move_to_play = best_sf_move
                        board.push(move_to_play)
                        continue

                # Unlabeled ply: advance fast
                if mode in (2, 3) and board.turn == net_color and policy_model is not None:
                    mv, _, _, _ = select_move_1ply(policy_model, board, cpu_dev, temperature=0.10 if fm < 8 else 0.0)
                    board.push(mv)
                elif mode in (1, 3) and ((mode == 1 and board.turn == net_color) or (mode == 3 and board.turn != net_color)):
                    mv = halfkp.best_move(board)
                    if mv is None:
                        res = sf.play(board, chess.engine.Limit(depth=8))
                        mv = res.move
                    if mv is None:
                        break
                    board.push(mv)
                else:
                    res = sf.play(board, chess.engine.Limit(depth=8))
                    if res.move is None:
                        break
                    board.push(res.move)

            games_played += 1
    finally:
        halfkp.close()
        try:
            sf.quit()
        except Exception:
            pass


def save_shard(path: str, buf: list):
    pieces = np.stack([b[0] for b in buf], axis=0).astype(np.int8)
    meta = np.stack([b[1] for b in buf], axis=0).astype(np.uint8)
    fullmove = np.array([b[2] for b in buf], dtype=np.uint16)
    source = np.array([b[3] for b in buf], dtype=np.uint8)
    is_tactical = np.array([b[4] for b in buf], dtype=np.uint8)
    mv_idx = np.stack([b[5] for b in buf], axis=0).astype(np.int16)
    mv_cp = np.stack([b[6] for b in buf], axis=0).astype(np.int16)
    mv_prob = np.stack([b[7] for b in buf], axis=0).astype(np.float16)
    wdl = np.stack([b[8] for b in buf], axis=0).astype(np.float16)
    cp = np.array([b[9] for b in buf], dtype=np.int16)
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        pieces=pieces, meta=meta, fullmove=fullmove, source=source,
        is_tactical=is_tactical, mv_idx=mv_idx, mv_cp=mv_cp, mv_prob=mv_prob,
        wdl=wdl, cp=cp,
    )
    os.replace(tmp, path)
    # Return compact stats
    src_counts = {int(k): int((source == k).sum()) for k in range(4)}
    tac_pct = 100.0 * is_tactical.mean()
    buckets = {m: int(((fullmove >= m - 2) & (fullmove <= m + 2)).sum()) for m in (5, 10, 20, 30, 40, 50, 60)}
    return src_counts, tac_pct, buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stockfish", default=STOCKFISH_PATH)
    ap.add_argument("--shards-dir", default="/home/rwilson/chess_policy_net/shards")
    ap.add_argument("--val-path", default="/home/rwilson/chess_policy_net/val_fixed.npz")
    ap.add_argument("--ckpt-dir", default="/home/rwilson/chess_policy_net/checkpoints")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=4096)
    ap.add_argument("--label-depth", type=int, default=12)
    ap.add_argument("--halfkp-ms", type=int, default=100)
    ap.add_argument("--dagger-ratio", type=float, default=0.50)
    args = ap.parse_args()

    os.makedirs(args.shards_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    existing = sorted(f for f in os.listdir(args.shards_dir) if f.startswith("shard_") and f.endswith(".npz"))
    next_idx = int(existing[-1].split("_")[1].split(".")[0]) + 1 if existing else 0

    out_q = mp.Queue(maxsize=4096)
    stop_ev = mp.Event()

    def handle_sig(sig, frame):
        stop_ev.set()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    procs = []
    for i in range(args.workers):
        p = mp.Process(target=worker_loop, args=(i, out_q, stop_ev, args), daemon=True)
        p.start()
        procs.append(p)

    print(f"[gen] Started {args.workers} workers | label_depth={args.label_depth} MultiPV=5 | shard_size={args.shard_size} | next_shard={next_idx} | halfkp={os.path.exists(HALFKP_CLI)}", flush=True)

    buf = []
    t_start = time.time()
    t_shard = time.time()
    total = 0
    try:
        while not stop_ev.is_set():
            try:
                item = out_q.get(timeout=1.0)
            except Exception:
                continue
            buf.append(item)
            total += 1
            if total % 512 == 0:
                dt = max(1e-3, time.time() - t_start)
                print(f"[gen] collected={total} ({total/dt:.1f} pos/s) | buf={len(buf)}/{args.shard_size}", flush=True)
            if len(buf) >= args.shard_size:
                if not os.path.exists(args.val_path):
                    src, tac, bkts = save_shard(args.val_path, buf)
                    dt_s = time.time() - t_shard
                    print(f"[gen] SAVED FIXED VAL {args.val_path} ({len(buf)} pos in {dt_s:.1f}s) | tac={tac:.1f}% | src={src} | move_buckets={bkts}", flush=True)
                else:
                    sp = os.path.join(args.shards_dir, f"shard_{next_idx:06d}.npz")
                    src, tac, bkts = save_shard(sp, buf)
                    dt_s = time.time() - t_shard
                    print(f"[gen] SAVED shard_{next_idx:06d}.npz ({len(buf)} pos in {dt_s:.1f}s, {len(buf)/max(dt_s,1e-3):.1f} pos/s) | tac={tac:.1f}% | src={src} | move_buckets={bkts}", flush=True)
                    next_idx += 1
                buf = []
                t_shard = time.time()
    finally:
        stop_ev.set()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


if __name__ == "__main__":
    main()

