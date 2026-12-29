#!/usr/bin/env python3
"""
Private Stockfish-19 supervised dataset generator with automatic Growing Horizon.
Generates diverse quiet + tactical positions labeled with Stockfish centipawn scores
and game outcomes (WDL), saved as compact .npz shards (~80 bytes/position).
"""
import argparse
import glob
import multiprocessing as mp
import os
import random
import signal
import time
import numpy as np
import chess
import chess.engine

SHARD_SIZE = 10000
PAD_IDX    = 773
MAX_ACT    = 38

_stop_flag = False

def _handle_sig(signum, frame):
    global _stop_flag
    _stop_flag = True


def horizon_for_shard(shard_id: int, fixed_depth: int = 0):
    """Automatic growing-horizon schedule: (label_depth, play_depth)."""
    if fixed_depth > 0:
        return fixed_depth, max(6, fixed_depth - 2)
    if shard_id < 10:
        return 10, 8
    elif shard_id < 30:
        return 12, 10
    elif shard_id < 70:
        return 14, 11
    else:
        return 16, 12



def pack_board_state(board: chess.Board) -> np.ndarray:
    """33-byte canonical board state matching chess_rules.h piece codes (0..12)."""
    sq_codes = [0] * 64
    for sq, piece in board.piece_map().items():
        # chess_rules.h: WP=1..WK=6, BP=7..BK=12
        sq_codes[sq] = piece.piece_type if piece.color == chess.WHITE else (piece.piece_type + 6)
    out = np.zeros(33, dtype=np.uint8)
    for i in range(32):
        out[i] = (sq_codes[2 * i] & 0x0F) | ((sq_codes[2 * i + 1] & 0x0F) << 4)
    flags = 0 if board.turn == chess.WHITE else 1
    if board.has_kingside_castling_rights(chess.WHITE):  flags |= 2
    if board.has_queenside_castling_rights(chess.WHITE): flags |= 4
    if board.has_kingside_castling_rights(chess.BLACK):  flags |= 8
    if board.has_queenside_castling_rights(chess.BLACK): flags |= 16
    out[32] = flags
    return out

def encode_afterstate_indices(board: chess.Board, view_color: bool) -> np.ndarray:
    out = np.full(MAX_ACT, PAD_IDX, dtype=np.uint16)
    n = 0
    is_black_view = (view_color == chess.BLACK)
    for sq, piece in board.piece_map().items():
        r = sq >> 3
        c = sq & 7
        if is_black_view:
            r = 7 - r
        mapped = (r << 3) | c
        pt = piece.piece_type - 1
        plane = pt if (piece.color == view_color) else (6 + pt)
        out[n] = (plane << 6) | mapped
        n += 1

    if not is_black_view:
        if board.has_kingside_castling_rights(chess.WHITE):  out[n] = 768; n += 1
        if board.has_queenside_castling_rights(chess.WHITE): out[n] = 769; n += 1
        if board.has_kingside_castling_rights(chess.BLACK):  out[n] = 770; n += 1
        if board.has_queenside_castling_rights(chess.BLACK): out[n] = 771; n += 1
    else:
        if board.has_kingside_castling_rights(chess.BLACK):  out[n] = 768; n += 1
        if board.has_queenside_castling_rights(chess.BLACK): out[n] = 769; n += 1
        if board.has_kingside_castling_rights(chess.WHITE):  out[n] = 770; n += 1
        if board.has_queenside_castling_rights(chess.WHITE): out[n] = 771; n += 1

    if board.ep_square is not None:
        out[n] = 772
        n += 1
    return out


def next_shard_id(shards_dir: str) -> int:
    existing = glob.glob(os.path.join(shards_dir, "shard_*.npz"))
    if not existing:
        return 0
    nums = []
    for p in existing:
        base = os.path.basename(p)
        try:
            nums.append(int(base.split("_")[1].split(".")[0]))
        except Exception:
            pass
    return (max(nums) + 1) if nums else 0


def worker_loop(worker_id: int, sf_path: str, shared_depth, out_q: mp.Queue, stop_ev: mp.Event):
    try:
        os.nice(15)
    except Exception:
        pass
    rng = random.Random(int(time.time() * 1000) ^ (worker_id * 2654435761))
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 32})

    try:
        while not stop_ev.is_set():
            cur_d = int(shared_depth.value)
            limit_eval = chess.engine.Limit(depth=cur_d)

            board = chess.Board()
            open_plies = rng.randint(6, 12)
            aborted_open = False
            for _ in range(open_plies):
                if board.is_game_over():
                    aborted_open = True
                    break
                legal = list(board.legal_moves)
                if not legal:
                    aborted_open = True
                    break
                board.push(rng.choice(legal))
            if aborted_open or board.is_game_over():
                continue

            game_samples = []
            adjudicate_winner = None
            high_score_streak = 0
            draw_streak = 0

            for ply in range(180):
                if stop_ev.is_set() or board.is_game_over(claim_draw=True):
                    break

                if ply < 40 and rng.random() < 0.05:
                    legal = list(board.legal_moves)
                    board.push(rng.choice(legal))
                    continue

                info = engine.analyse(board, limit_eval)
                pv = info.get("pv")
                score_obj = info.get("score")
                if not pv or score_obj is None:
                    break
                best_move = pv[0]
                stm = board.turn
                sc_stm = score_obj.pov(stm)

                if sc_stm.is_mate():
                    mate_in = sc_stm.mate()
                    cp_stm = 10000 if (mate_in is not None and mate_in > 0) else -10000
                else:
                    cp_stm = int(sc_stm.score(mate_score=10000))

                if abs(cp_stm) >= 1200:
                    high_score_streak += 1
                    if high_score_streak >= 4:
                        white_wins = (cp_stm > 0) if (stm == chess.WHITE) else (cp_stm < 0)
                        adjudicate_winner = 1.0 if white_wins else 0.0
                        break
                else:
                    high_score_streak = 0

                if ply >= 50 and abs(cp_stm) <= 15:
                    draw_streak += 1
                    if draw_streak >= 10:
                        adjudicate_winner = 0.5
                        break
                else:
                    draw_streak = 0

                is_quiet = (not board.is_check()) and (not board.is_capture(best_move)) and (best_move.promotion is None)
                if abs(cp_stm) <= 1600 and (is_quiet or rng.random() < 0.10):
                    view_color = not stm
                    idx = encode_afterstate_indices(board, view_color)
                    cp_view = int(max(-10000, min(10000, -cp_stm)))
                    game_samples.append((idx, cp_view, view_color == chess.WHITE, pack_board_state(board)))

                board.push(best_move)

            if not game_samples:
                continue

            if adjudicate_winner is not None:
                res_white = adjudicate_winner
            elif board.is_checkmate():
                res_white = 1.0 if (board.turn == chess.BLACK) else 0.0
            else:
                res_white = 0.5

            batch = []
            for idx, cp_view, view_is_white, bp in game_samples:
                wdl_view = res_white if view_is_white else (1.0 - res_white)
                batch.append((idx, cp_view, wdl_view, bp))
            out_q.put(batch)
    finally:
        try:
            engine.quit()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--shards-dir", default="/Users/rwilson/Dropbox/dev/chess_retrain/shards")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--depth", type=int, default=0, help="0 = automatic growing horizon (d10->d12->d14->d16)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--max-positions", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.shards_dir, exist_ok=True)
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    shard_id = next_shard_id(args.shards_dir)
    cur_label_d, cur_play_d = horizon_for_shard(shard_id, args.depth)
    shared_depth = mp.Value("i", cur_label_d)

    stop_ev = mp.Event()
    out_q = mp.Queue(maxsize=64)
    procs = []
    for wid in range(args.workers):
        p = mp.Process(target=worker_loop, args=(wid, args.stockfish, shared_depth, out_q, stop_ev), daemon=True)
        p.start()
        procs.append(p)

    buf_idx, buf_cp, buf_wdl, buf_bp = [], [], [], []
    total_saved = 0
    total_seen = 0
    t0 = time.time()
    last_log = t0

    mode_str = f"growing (d10->d12->d14->d16), starting at d{cur_label_d}" if args.depth == 0 else f"fixed d{cur_label_d}"
    print(f"[horizon] Schedule: {mode_str} | next_shard={shard_id}", flush=True)
    print(f"[gen] Started {args.workers} Stockfish workers (horizon=d{cur_label_d}, nice=15).", flush=True)

    def flush_shard():
        nonlocal shard_id, total_saved, cur_label_d, cur_play_d
        if not buf_idx:
            return
        tmp_path = os.path.join(args.shards_dir, f".tmp_shard_{shard_id:06d}.npz")
        fin_path = os.path.join(args.shards_dir, f"shard_{shard_id:06d}.npz")
        np.savez(
            tmp_path,
            idx=np.stack(buf_idx, axis=0).astype(np.uint16),
            cp=np.array(buf_cp, dtype=np.int16),
            wdl=np.array(buf_wdl, dtype=np.float16),
            board_packed=np.stack(buf_bp, axis=0).astype(np.uint8),
        )
        os.replace(tmp_path, fin_path)
        n = len(buf_idx)
        total_saved += n
        dt = time.time() - t0
        print(f"[gen] Saved {os.path.basename(fin_path)} ({n} pos) | horizon=d{cur_label_d} | run_saved={total_saved} | rate={total_saved/max(dt,1e-3):.1f} pos/s", flush=True)
        buf_idx.clear(); buf_cp.clear(); buf_wdl.clear(); buf_bp.clear()
        shard_id += 1

        new_label_d, new_play_d = horizon_for_shard(shard_id, args.depth)
        if new_label_d != cur_label_d:
            print(f"*** [horizon] STEPPED UP: d{cur_label_d} -> d{new_label_d} (shard {shard_id}, ~{shard_id*10}k+ positions) ***", flush=True)
            cur_label_d, cur_play_d = new_label_d, new_play_d
            shared_depth.value = cur_label_d

    try:
        while not _stop_flag:
            try:
                batch = out_q.get(timeout=1.0)
            except Exception:
                continue
            for idx, cp_v, wdl_v, bp in batch:
                buf_idx.append(idx)
                buf_cp.append(cp_v)
                buf_wdl.append(wdl_v)
                buf_bp.append(bp)
                total_seen += 1
                if len(buf_idx) >= args.shard_size:
                    flush_shard()
                if args.max_positions > 0 and total_seen >= args.max_positions:
                    break

            now = time.time()
            if now - last_log >= 10.0:
                dt = now - t0
                print(f"[gen] horizon=d{cur_label_d} | seen={total_seen} (buf={len(buf_idx)}, saved={total_saved}) | rate={total_seen/max(dt,1e-3):.1f} pos/s", flush=True)
                last_log = now

            if args.max_positions > 0 and total_seen >= args.max_positions:
                break
    finally:
        stop_ev.set()
        flush_shard()
        for p in procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
        print(f"[gen] Stopped cleanly. Saved this run: {total_saved}", flush=True)


if __name__ == "__main__":
    main()
