# Tic-Tac-Toe WarGames Trainer — Weights Guide

This folder contains the WarGames-style tic-tac-toe neural-network trainer and the
weights it learned by playing against itself.

| File | What it is |
|---|---|
| `ttt_wargames.c` | Source code of the trainer (C, ncurses) |
| `ttt_wargames` | Compiled program (rebuild with the command below if missing) |
| `ttt_weights.json` | The trained weights of both networks (Net X and Net O), saved as JSON |
| `README.md` | This guide |

**The short version:** there are **two** small neural networks, `net_x` (plays as X, the
first player) and `net_o` (plays as O, the second player). Each one looks at the board
**after** a candidate move and returns a single number: how good that board is for the
player who just moved. To pick a move, try every empty square and keep the one with the
best score; finished games are scored exactly (win = +1, loss = -1, draw = 0) instead of
asking the network. The networks are standard dense layers, so any AI library — or plain
Python — can load them.

---

## 1. Quick start

### Build (macOS)

```sh
cd ~/Desktop/TTT/TTT
clang -O2 -Wall -Wextra -o ttt_wargames ttt_wargames.c -lncurses -lm
```

On Linux use `gcc` instead of `clang` (same flags).

### Run

| Command | What it does |
|---|---|
| `./ttt_wargames` | WarGames-style ncurses display: watch the two networks train by self-play. Loads `ttt_weights.json` first if it exists. |
| `./ttt_wargames --headless` | Train without the display (default 40,000 games), print benchmarks against minimax and random play, then save the weights. |
| `./ttt_wargames --headless --games 100000` | Train a different number of games. If weights were loaded, this many **additional** games are played. |
| `./ttt_wargames --fresh` | Ignore any existing weights file and start from random weights. |
| `./ttt_wargames --weights my.json` | Use a different weights file (loaded at start, written on save). |
| `./ttt_wargames --headless --games 0 --no-save` | Load the weights and only run the benchmark, leaving the file untouched. |
| `./ttt_wargames --save-every 10` | Display: auto-save every 10 games instead of every 100. |
| `./ttt_wargames --save-every 0` | Turn periodic auto-save off (`s` and `q` still save). |
| `./ttt_wargames --headless --save-every 100` | Headless: also auto-save every 100 games during training (in addition to the save at the end). |
| `./ttt_wargames --seed 1` | Fix the random seed (reproducible runs). |
| `./ttt_wargames --help` | Show all options. |

The weights file defaults to `ttt_weights.json` in the **current directory**, so run the
program from this folder (or pass `--weights ~/Desktop/TTT/TTT/ttt_weights.json`).

**Continue training later:** just run `./ttt_wargames` (or `--headless`) again. The saved
networks and the `games_trained` counter are loaded, and training continues from there.
The Adam optimizer's internal state is *not* saved; it restarts from zero, which does not
change how the loaded networks play.

### Saving and loading

- **At startup** (display or headless): if the weights file exists and `--fresh` was not
  given, `net_x`, `net_o` and `games_trained` are loaded from it. The display shows
  "Loaded weights from …" for a few seconds; headless prints it as its second line.
- **Headless:** when training finishes, the weights are saved automatically and the
  program prints `Weights saved to …` (`--no-save` turns this off). Headless runs do
  **not** auto-save periodically unless you pass `--save-every N`; then the weights are
  saved every N games during training as well, and the program reports how many periodic
  saves it made.
- **Display:** the weights are **auto-saved every 100 training games** by default
  (change with `--save-every N`, e.g. `--save-every 10`; `--save-every 0` turns it off).
  The interval counts games played since the last save, load, or reset, so with weights
  loaded at 60,000 games the next auto-save is at 60,100. You can also press `s` to save
  at any time, and pressing `q` to quit saves. After quitting, the terminal shows
  `Weights saved to … (N games trained)`. So even if the window is closed or the program
  is killed, at most about the last 100 games of training are lost.
- **Atomic writes:** every save (auto-save, `s`, `q`, headless) first writes the complete
  JSON to `<weights file>.tmp` in the same folder and then `rename()`s it over the
  weights file. A reader (for example a Python script loading the weights while training
  runs) therefore always sees either the previous complete file or the new complete file,
  never a half-written one, and an interrupted save cannot corrupt the saved weights.
- If an auto-save fails (for example the folder is not writable), the display shows
  "AUTO-SAVE FAILED", headless prints a warning, and training continues; the next
  interval tries again.
- If the weights file exists but is damaged, the program prints an error with the line
  number and exits without changing the file. Fix or move the file, or use `--fresh`.

### Keys in the ncurses display

| Key | Action |
|---|---|
| `+` / `-` (or arrow keys) | Faster / slower |
| `Space` | Pause / resume |
| `t` | Turbo on/off (500 training games between displayed games) |
| `r` | Reset both networks to random weights and the game counter to 0 (the file is not changed until the next save) |
| `s` | **Save weights now** — a message confirms "Saved weights to …" |
| `q` | Quit — **weights are saved automatically** |

The line under the help bar shows the weights file and its status:
`[not saved yet]`, `[saved]`, or `[unsaved changes]`, followed by the auto-save setting
(`auto-save every 100 games` or `auto-save off`).

> Note: `q` always saves, even if you pressed `r` to reset. To keep an older set of
> weights, copy `ttt_weights.json` somewhere first, or run with `--weights other.json`.

---

## 2. Board cell numbering

The board is a list of 9 cells in **row-major** order, numbered `0` to `8`:

```
 cell index                 row, column
+---+---+---+             +-------+-------+-------+
| 0 | 1 | 2 |             | 0,0   | 0,1   | 0,2   |
+---+---+---+             +-------+-------+-------+
| 3 | 4 | 5 |             | 1,0   | 1,1   | 1,2   |
+---+---+---+             +-------+-------+-------+
| 6 | 7 | 8 |             | 2,0   | 2,1   | 2,2   |
+---+---+---+             +-------+-------+-------+

index = 3 * row + column          row = index // 3          column = index % 3
```

`0` is the top-left corner, `4` is the center, `8` is the bottom-right corner.

The 8 winning lines are:

```
rows:      (0,1,2) (3,4,5) (6,7,8)
columns:   (0,3,6) (1,4,7) (2,5,8)
diagonals: (0,4,8) (2,4,6)
```

A **move** returned by any of the code below is a cell index `0..8`.

---

## 3. Players, input encoding, and the "afterstate" idea

**Player values on the board.** In the trainer's board arrays, X = `+1`, O = `-1`,
empty = `0`. The Python examples below use the same convention: `board` is a list of
9 ints, and `player` is `+1` for X or `-1` for O.

**Afterstate.** The network does not look at the current board, and it does not output
9 move scores. It scores a board **after** the player has placed a piece — the
"afterstate". To evaluate a candidate move, put your piece on that square, encode the
resulting board, and ask the network how good it is.

**Encoding** (the 9 network inputs), from the point of view of the player `p` who just
moved:

| Cell contains | Input value |
|---|---|
| `p`'s own piece | `+1` |
| the opponent's piece | `-1` |
| empty | `0` |

In general: `input[i] = 0 if board[i] == 0 else (+1 if board[i] == p else -1)`.

```
Example: X to move                 after X plays cell 8:
     X | O |                            X | O |
    ---+---+---                        ---+---+---
       | X |                              | X |
    ---+---+---                        ---+---+---
     O |   |                            O |   | X

board = [1, -1, 0,  0, 1, 0,  -1, 0, 0]
candidate move 8 for X (p = +1)
  -> board after move = [1, -1, 0,  0, 1, 0,  -1, 0, 1]
  -> network input    = [1, -1, 0,  0, 1, 0,  -1, 0, 1]   (X is "own")

If instead O (p = -1) were the one who had just moved, "own" would mean O, so the
same board would be encoded with the signs flipped:
  -> network input    = [-1, 1, 0,  0, -1, 0,  1, 0, -1]
```

**Two networks.** `net_x` was trained for X and `net_o` for O. Use `net_x` when the
player to move is X and `net_o` when it is O.

**Output.** One number, roughly between -1 and +1: the expected result for the player
who just moved (`+1` = win, `0` = draw, `-1` = loss). Higher is better for that player.
During training a draw counted as `-0.05` (a small penalty so the nets prefer winning
over merely drawing), so drawish positions tend to score slightly below 0.

---

## 4. Move selection (exactly as in `ttt_wargames.c`)

This is the greedy move used for play and benchmarks (functions `after_value` and
`best_after_move`). During training the program sometimes plays a random move instead
(exploration); to *use* the weights, apply the greedy rule below.

```
score(board_after_move, p, net):
    if board_after_move has a winning line:
        return +1.0 if the winner is p else -1.0      # exact: game over
    if board_after_move is full (no winner):
        return  0.0                                   # exact: draw
    return net( encode(board_after_move, p) )         # network's value

choose_move(board, p):
    net  = net_x if p == +1 else net_o
    best = none;  best_score = -infinity
    for i = 0, 1, ..., 8:                             # lowest index first
        if board[i] is not empty: skip
        b2 = copy of board with b2[i] = p
        v  = score(b2, p, net)
        if best is none or v > best_score:            # strictly greater:
            best = i;  best_score = v                 # ties keep the lower index
    return best
```

Notes:

- A winning move scores exactly `+1`. The network output is not clamped, so in
  principle a non-terminal position could be scored above 1; on trained weights this
  does not happen in practice.
- Ties go to the lowest cell index (deterministic).
- The position must not already be finished, and `p` must be the player whose turn it is
  (X moves when the number of X pieces equals the number of O pieces).

---

## 5. Network architecture and math

Each network is a 2-layer multilayer perceptron (MLP), i.e. a fully connected /
dense feed-forward network:

```
9 inputs  --->  40 hidden units (ReLU)  --->  1 linear output
```

| Tensor | Shape in the JSON | Meaning |
|---|---|---|
| `w1` | 40 × 9 — array of 40 rows, each with 9 numbers | `w1[j][i]` = weight from input `i` (cell `i`) to hidden unit `j` |
| `b1` | 40 — flat array | hidden biases, `b1[j]` |
| `w2` | 40 — flat array | `w2[j]` = weight from hidden unit `j` to the output |
| `b2` | scalar number | output bias |

Parameters per network: 40×9 + 40 + 40 + 1 = **441**. Both networks together: 882.
All values are IEEE-754 double precision, written with 17 significant digits so they
reload bit-for-bit exactly.

Forward pass, with input vector `x[0..8]`:

```
z1[j] = b1[j] + sum_{i=0..8}  w1[j][i] * x[i]        for j = 0..39
h[j]  = max(0, z1[j])                                (ReLU)
y     = b2 + sum_{j=0..39} w2[j] * h[j]              (linear output = value)
```

In matrix form: `y = w2 · relu(W1 · x + b1) + b2`, where `W1` is 40×9 and `w2` is a
vector of 40.

For library layers: a PyTorch `nn.Linear(9, 40)` stores its weight as
`[out_features, in_features]` = 40×9, exactly the layout of `w1`. A Keras `Dense`
kernel is stored as `[in, out]`, so it needs the transpose (`W1.T`).

---

## 6. `ttt_weights.json` schema

```json
{
  "format_version": 1,
  "program": "ttt_wargames",
  "architecture": {
    "type": "afterstate_value_mlp",
    "inputs": 9,
    "hidden": 40,
    "outputs": 1,
    "activation": "relu",
    "output_activation": "linear"
  },
  "board_layout": "row-major 0..8: [0,1,2 / 3,4,5 / 6,7,8]",
  "encoding": { "own": 1, "opponent": -1, "empty": 0 },
  "games_trained": 40000,
  "net_x": {
    "w1": [ [ ... 9 numbers ... ], "... 40 rows in total ..." ],
    "b1": [ "... 40 numbers ..." ],
    "w2": [ "... 40 numbers ..." ],
    "b2": 0.0
  },
  "net_o": {
    "w1": [ "..." ],
    "b1": [ "..." ],
    "w2": [ "..." ],
    "b2": 0.0
  }
}
```

(The quoted `"..."` entries are placeholders standing in for the numbers.)

| Field | Meaning |
|---|---|
| `format_version` | File format version (currently 1) |
| `architecture` | Layer sizes and activations; the trainer refuses a file whose sizes differ from 9 / 40 / 1 |
| `board_layout`, `encoding` | Informational: how inputs map to cells and values |
| `games_trained` | Self-play games trained so far (restored on load) |
| `net_x` | Network used when X is to move |
| `net_o` | Network used when O is to move |

The trainer's loader is tolerant: it accepts any whitespace or key order, a UTF-8 BOM,
`w1` as a flat 360-number array (row-major) as well as 40×9, `w2` as `[[...40...]]` as
well as flat 40, `b2` as `[x]` as well as a scalar, and ignores unknown keys.

---

## 7. Which AI libraries can use these weights?

Any of them. The model is a plain 2-layer dense MLP with a ReLU in the middle — one of
the most common building blocks in machine learning — and the file is ordinary JSON.
No special runtime or model format is needed:

- **Pure Python** — `json` only, no dependencies (example 8.1).
- **NumPy** — one matrix multiply per layer (example 8.2).
- **PyTorch** — two `nn.Linear` layers plus `relu` (example 8.3).
- **TensorFlow / Keras** — `keras.Sequential([Dense(40, activation="relu", input_shape=(9,)), Dense(1)])`,
  loading with `layers[0].set_weights([np.array(w1).T, np.array(b1)])` and
  `layers[1].set_weights([np.array(w2).reshape(40, 1), np.array([b2])])`.
- **JAX / Flax**, **scikit-learn** (`MLPRegressor` with
  `coefs_ = [W1.T, w2.reshape(40, 1)]`), **ONNX** (`Gemm` + `Relu` + `Gemm`),
  **JavaScript** (plain arrays or TensorFlow.js `tf.layers.dense`), **C/C++**, Swift,
  etc. — the forward pass in section 5 is about 10 lines in any language.

Because the network only scores afterstates, the move-selection loop from section 4
(try each empty cell, apply the exact win/draw scores) has to be written around it in
whatever language you use.

---

## 8. Code examples

### 8.1 Pure Python (no dependencies)

```python
import json

WIN_LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]

def load_weights(path="ttt_weights.json"):
    with open(path) as f:
        return json.load(f)

def winner(board):
    """+1 if X has three in a row, -1 if O does, else 0."""
    for a, b, c in WIN_LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0

def net_value(net, x):
    """Forward pass: 9 -> 40 ReLU -> 1 linear."""
    h = []
    for j in range(40):
        z = net["b1"][j] + sum(net["w1"][j][i] * x[i] for i in range(9))
        h.append(z if z > 0.0 else 0.0)
    return net["b2"] + sum(net["w2"][j] * h[j] for j in range(40))

def encode(board, p):
    """+1 = p's own pieces, -1 = opponent's pieces, 0 = empty."""
    return [0.0 if v == 0 else (1.0 if v == p else -1.0) for v in board]

def after_value(net, board_after, p):
    w = winner(board_after)
    if w != 0:
        return 1.0 if w == p else -1.0
    if all(v != 0 for v in board_after):
        return 0.0
    return net_value(net, encode(board_after, p))

def choose_move(weights, board, p):
    """board: 9 ints (X=+1, O=-1, empty=0). p: +1 for X, -1 for O. Returns cell 0..8."""
    net = weights["net_x"] if p == 1 else weights["net_o"]
    best, best_score = None, None
    for i in range(9):
        if board[i] != 0:
            continue
        b2 = list(board)
        b2[i] = p
        v = after_value(net, b2, p)
        if best is None or v > best_score:
            best, best_score = i, v
    return best

if __name__ == "__main__":
    W = load_weights()
    board = [0] * 9
    print("X opens with cell", choose_move(W, board, 1))
    board = [1, 0, 0,  0, -1, 0,  0, 0, 0]
    print("X replies with cell", choose_move(W, board, 1))
```

### 8.2 NumPy forward pass

```python
import json
import numpy as np

with open("ttt_weights.json") as f:
    W = json.load(f)

def make_forward(net):
    W1 = np.array(net["w1"], dtype=np.float64)   # (40, 9)
    b1 = np.array(net["b1"], dtype=np.float64)   # (40,)
    w2 = np.array(net["w2"], dtype=np.float64)   # (40,)
    b2 = float(net["b2"])                        # scalar
    def forward(x):                              # x: shape (9,)
        h = np.maximum(0.0, W1 @ np.asarray(x, dtype=np.float64) + b1)
        return float(w2 @ h + b2)
    return forward

fx = make_forward(W["net_x"])
fo = make_forward(W["net_o"])

# value of the empty board after X plays the center (cell 4)
x = np.zeros(9); x[4] = 1.0
print("net_x value:", fx(x))
```

Use `fx` / `fo` in place of `net_value` inside the `choose_move` loop from 8.1.

### 8.3 PyTorch

```python
import json
import torch
import torch.nn as nn

class AfterstateValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(9, 40)   # weight (40, 9), bias (40,)
        self.fc2 = nn.Linear(40, 1)   # weight (1, 40), bias (1,)

    def forward(self, x):             # x: (batch, 9) or (9,)
        return self.fc2(torch.relu(self.fc1(x)))

def load_net(d):
    m = AfterstateValueNet().double()
    with torch.no_grad():
        m.fc1.weight.copy_(torch.tensor(d["w1"], dtype=torch.float64))             # (40, 9)
        m.fc1.bias.copy_(torch.tensor(d["b1"], dtype=torch.float64))               # (40,)
        m.fc2.weight.copy_(torch.tensor(d["w2"], dtype=torch.float64).view(1, 40))
        m.fc2.bias.copy_(torch.tensor([d["b2"]], dtype=torch.float64))
    m.eval()
    return m

with open("ttt_weights.json") as f:
    W = json.load(f)
net_x = load_net(W["net_x"])
net_o = load_net(W["net_o"])

with torch.no_grad():
    x = torch.zeros(9, dtype=torch.float64); x[4] = 1.0
    print("net_x value:", net_x(x).item())
```

Again, wrap the network in the move-selection loop from section 4 (including the exact
win/draw scores) to get a move.

---

## 9. How well does it play?

The trainer benchmarks the greedy networks against a perfect minimax player and against
random play, and checks every reachable position exhaustively. Run

```sh
./ttt_wargames --headless --games 0 --no-save
```

to print the exact numbers for the weights currently in `ttt_weights.json`.

The `ttt_weights.json` shipped in this folder was produced with
`./ttt_wargames --headless --fresh --seed 12 --games 60000`:

| Benchmark | Net X (plays first) | Net O (plays second) |
|---|---|---|
| vs perfect minimax, 200 games | 0 wins, 200 draws, **0 losses** | 0 wins, 200 draws, **0 losses** |
| vs random play, 1000 games | 98.8% wins, 1.2% draws, **0.0% losses** | 88.0% wins, 12.0% draws, **0.0% losses** |
| exhaustive: greedy move optimal | 94.9% of reachable positions | 96.8% of reachable positions |
| exhaustive: greedy move never throws away a non-losing position | 98.7% | 99.0% |

Progress to Expert: 99.0% [EXPERT].

An independent Python check using the code in section 8.1 walked the entire game tree
from the empty board against **every** possible opponent strategy: neither net can be
made to lose a game that starts from the empty board. The Python move picker chose the
same move as the C program in all 4,520 reachable positions.

One caveat: "never loses" holds for games that start from the empty board. If a game is
started from an arbitrary position (for example a puzzle set up by hand, including
positions that normal play never reaches), there are some positions where a net picks a
move that is not optimal — see the exhaustive percentages above.
