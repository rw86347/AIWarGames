# chess_wargames — WarGames-style chess self-play trainer

Two small neural nets (Net White and Net Black) learn chess by playing each other.
Matches are shown in an ncurses “GLOBAL THERMONUCLEAR WAR” display, modeled on the
tic-tac-toe trainer in the parent `TTT` folder.

![Network diagram](chess_network.png)

## Architecture chosen (and why)

**Chosen: compact afterstate value MLP (CPU evaluation network)**

```
INPUT 773  →  HIDDEN 64 ReLU  →  OUTPUT 1 (linear value)
```

- **773 inputs**: 12×64 piece planes from the **side-to-move perspective**
  (own P,N,B,R,Q,K then opponent P,N,B,R,Q,K; board vertically flipped when Black
  moves), plus 4 relative castling rights and 1 en-passant-available flag.
- **64 ReLU** hidden units, He/Kaiming init, **Adam** optimizer.
- **1 linear** output ≈ value in a soft [-1, +1] range (+1 = win for that side).
- **~49,601 parameters per net** (two nets total).

**Move choice:** enumerate every legal afterstate, score it with that side’s net,
pick the maximum (ε-greedy while training). Immediate mates/draws are classified
exactly by the rules engine.

**Learning:** self-play TD(0) on afterstates — the previous afterstate’s target is
`−V_opponent(new_afterstate)`, and terminals use `+1 / 0 / −1`.

### What we researched and rejected

| Style | Why not for this trainer |
| --- | --- |
| **AlphaZero / Leela** residual CNN + policy/value + **MCTS** | Needs GPU-scale compute and millions of games; not watchable self-play in one C file on a Mac CPU. |
| **Stockfish NNUE** (HalfKP sparse features, efficiently updatable) | Excellent for CPU *evaluation inside alpha-beta*, but training uses a specialized pipeline (nodchip-style) and huge labeled data — not from-scratch TD self-play in a single file. |
| **Transformers** | Too heavy for a libc+ncurses Mac CPU toy trainer. |
| **Plain tiny MLP on hand features only** | Weaker encoding; the 12×64 plane encoding is the standard “AlphaZero-lite” board tensor without the CNN/MCTS stack. |

**Tradeoff:** this net can train and display on a laptop CPU with only `libc`, `libm`,
and `ncurses`. It will **not** reach Stockfish/Leela strength in a short run. Move
selection is 1-ply afterstate greedy (plus exploration), not deep search. Strength
grows with games trained, but draws dominate early because both nets are weak and
games length is capped.

Text diagram:

```
  [12×64 planes + castle + EP] 773
              │
              ▼
         ┌─────────┐
         │ 64 ReLU │
         └────┬────┘
              │
              ▼
           value 1
```

See `chess_network.png` for the drawn diagram.

## Build

```bash
cd ~/Desktop/TTT/Chess
clang -O2 -Wall -Wextra -o chess_wargames chess_wargames.c -lncurses -lm
```

On some Linux boxes you may need `-lncursesw` for wide/Unicode glyphs.

## Run

```bash
./chess_wargames                      # ncurses display
./chess_wargames --headless --games 2000
./chess_wargames --perft 4            # move-generator self-test
./chess_wargames --fresh              # ignore existing weights
./chess_wargames --weights my.json
./chess_wargames --save-every 10      # autosave every 10 games
```

### Display controls

| Key | Action |
| --- | --- |
| `+` / `−` (or arrows) | Speed up / slow down |
| `space` | Pause / resume |
| `t` | Turbo (many silent training games between shown games) |
| `s` | Save weights now |
| `r` | Reset both nets to random weights |
| `q` | Quit (saves weights) |

Unicode chess pieces are used when `LANG`/`LC_ALL` looks like UTF-8; otherwise ASCII `PNBRQK` / `pnbrqk`.

## Weights file

Default: `chess_weights.json` in the current directory (atomic write via `.tmp` + `rename`).

- Loaded automatically on startup unless `--fresh`.
- Display: autosave every **100** games by default (`--save-every N`, `0` = off), plus `s` and quit.
- Headless: saves once at the end by default; pass `--save-every N` for periodic saves.

JSON shape (abbreviated):

```json
{
  "format_version": 1,
  "program": "chess_wargames",
  "architecture": {
    "type": "afterstate_value_mlp",
    "inputs": 773,
    "hidden": 64,
    "outputs": 1,
    "activation": "relu",
    "output_activation": "linear"
  },
  "games_trained": 200,
  "net_white": { "w1": [...], "b1": [...], "w2": [...], "b2": [...] },
  "net_black": { "w1": [...], "b1": [...], "w2": [...], "b2": [...] }
}
```

`w1` is row-major `[hidden][inputs]` flattened (64×773). `w2` is `[1][64]`.

## Chess rules covered

All pieces, captures, castling (including through-check bans), en passant, promotion
(to N/B/R/Q), check, checkmate, stalemate, insufficient material (K vs K, K+N/B vs K,
K+B vs K+B), fifty-move rule, and a hard **200-ply** game cap (counted as a draw).

Move generation is checked with standard **perft** counts (start position depths 1–4
and Kiwipete depths 2–3).

## Limits

- Early training is mostly draws; decisive games appear as the nets improve.
- No opening book, no quiescence search, no transposition table.
- Not a UCI engine — it is a self-play trainer / spectator, like the TTT WarGames demo.
- A short run (hundreds of games) is for watching learning dynamics, not for beating humans.

## Files

| File | Purpose |
| --- | --- |
| `chess_wargames.c` | Full trainer source |
| `chess_wargames` | Compiled binary |
| `chess_weights.json` | Saved nets |
| `chess_network.png` | Architecture diagram |
| `README.md` | This file |
