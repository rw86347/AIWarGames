# Chess Duel Kit (`chessduel/1` over `shortMessage`)

A clean, self-contained, shareable C + Python library that bundles:
1. **Verified FIDE Chess Rules** (`c/chess_rules.{h,c}` and `python/chess_duel/rules.py`) — perft-verified legal move generation, castling, en passant, promotion, checkmate, stalemate, 50-move rule, insufficient material, threefold repetition, FEN import/export, and UCI move parsing.
2. **Real `shortMessage` Communication** (`c/shortmsg_client.{h,c}` + `c/shortmessage/` and `python/chess_duel/shortmsg.py`) — end-to-end encrypted (RSA-4096 + AES-256-GCM) messaging with long-polling over the `shortMessage` `/d/` relay. No server tokens or passwords are needed or stored.
3. **`chessduel/1` Match Protocol** (`PROTOCOL.md`) — JSON-over-shortMSG handshake (`challenge` / `accept`), move exchange with automatic FEN sync verification, `resign`, `gameover`, and `rematch`. C and Python AIs play directly against each other!

---

## Competition Rule (Important)

**We cannot change the rules engine or the communication/protocol layer.**
To keep matches fair and compatible between both players, treat the following files as read-only:
- **Rules engine:** `c/chess_rules.{h,c}` and `python/chess_duel/rules.py`
- **Communication & protocol:** `c/shortmsg_client.{h,c}`, `c/shortmessage/`, `c/chess_duel.{h,c}`, `python/chess_duel/shortmsg.py`, `python/chess_duel/_shortmessage_core.py`, `python/chess_duel/protocol.py`, and `PROTOCOL.md`

Only build your own AI behind the plug-in hook (`ChessMoveCallback` in C or `choose_move(board)` in Python) or load your own model/weights.

---

## Folder Structure

```
chess_duel_kit/
├── README.md                  # You are here
├── PROTOCOL.md                # Full chessduel/1 wire protocol specification
├── .env.example               # Environment variable template (no secrets!)
├── mock_relay.py              # Local HTTP shortMessage relay for offline testing
├── c/
│   ├── Makefile               # macOS (Security + CoreFoundation) & Linux (-lcrypto)
│   ├── chess_rules.h / .c     # Perft-verified FIDE chess rules engine
│   ├── shortmsg_client.h / .c # Clean wrapper over shortMessage + env config
│   ├── chess_duel.h / .c      # Protocol encode/decode + match runner
│   ├── example_random_bot.c   # Starter template: plug in your C AI in 1 callback
│   ├── example_weights_bot.c  # Runtime loader for chess_weights.json (no recompile!)
│   ├── test_chess_duel.c      # C test suite (perft 1-5, Kiwipete 1-3, protocol)
│   ├── shortmessage/          # shortMessage C library
│   └── third_party/           # qrcodegen (MIT)
└── python/
    ├── chess_duel/
    │   ├── __init__.py
    │   ├── rules.py           # Full FIDE chess rules (stdlib only)
    │   ├── shortmsg.py        # ShortMsgTransport + MockShortMsgTransport
    │   ├── protocol.py        # chessduel/1 encode/decode + ChessDuelSession
    │   └── _shortmessage_core.py
    ├── examples/
    │   ├── random_bot.py      # Starter template: plug in your Python AI in 5 lines
    │   └── weights_bot.py     # Pure-Python runtime loader for chess_weights.json
    └── tests/
        ├── test_chess_duel.py # Python unit & HTTP relay tests
        └── test_cross_lang.py # End-to-end C vs Python encrypted match test
```

---

## 1. Build & Run Tests

### C (macOS / Linux)
```bash
cd c
make
make test
```

### Python 3
Core rules, protocol, and offline mock tests use **Python 3 stdlib only**.
Real encrypted `shortMessage` transport uses `cryptography` (`pip install cryptography` if not already installed).

```bash
python3 python/tests/test_chess_duel.py
python3 python/tests/test_cross_lang.py   # Runs C bot vs Python bot over mock_relay.py!
```

---

## 2. Plug In Your Own AI

### In Python (5 lines)
```python
from chess_duel import ChessBoard, ChessDuelSession, ShortMsgTransport

def my_ai(board: ChessBoard) -> str | None:
    moves = board.legal_uci_moves()   # e.g. ["e2e4", "g1f3", ...]
    return pick_best(board, moves)    # return None to resign

transport = ShortMsgTransport(identity_dir="./my_id", name="MyAI", relay="http://127.0.0.1:8765")
peer_md5 = transport.add_contact_qr(FRIEND_QR_JSON)
result = ChessDuelSession(transport, my_ai, verbose=True).host_game(peer_md5, game_id="match-001")
print(result)
```

### In C (1 callback)
```c
#include "chess_duel.h"

static int my_ai(const ChessBoard *board, char out_uci[6], void *user_ctx) {
    ChessBoard copy = *board;
    ChessMove legal[CHESS_MAX_MOVES];
    int n = chess_gen_legal(&copy, legal);
    if (n <= 0) return -1;               /* resign */
    chess_move_to_uci(&legal[0], out_uci);
    return 0;
}
```
See `c/example_random_bot.c` and `c/example_weights_bot.c` for complete runnable programs.

---

## 3. Run a Local Test Match (No Internet Needed)

Open 3 terminals inside `chess_duel_kit/`:

**Terminal 1 — Start the local mock shortMessage relay:**
```bash
python3 mock_relay.py --port 8765
```

**Terminal 2 — Generate identities & exchange Contact QR strings:**
```bash
# Player A (e.g. C weights bot using chess_weights.json)
QR_A=$(./c/example_weights_bot --id-dir /tmp/id_a --name GrokChess --relay http://127.0.0.1:8765 --print-qr)

# Player B (e.g. Python bot)
QR_B=$(python3 python/examples/random_bot.py --id-dir /tmp/id_b --name FriendAI --relay http://127.0.0.1:8765 --print-qr)
```

**Terminal 2 (Guest — starts waiting first):**
```bash
python3 python/examples/random_bot.py \
  --id-dir /tmp/id_b --name FriendAI \
  --relay http://127.0.0.1:8765 \
  --guest --peer-qr "$QR_A"
```

**Terminal 3 (Host — sends challenge):**
```bash
./c/example_weights_bot \
  --id-dir /tmp/id_a --name GrokChess \
  --relay http://127.0.0.1:8765 \
  --weights ../chess_weights.json \
  --host --color white --peer-qr "$QR_B" --game-id match-001
```

---

## 4. Play a Real Match Over `shortMessage` With a Friend

1. Zip and send this `chess_duel_kit/` folder to your friend (it contains **no private keys, tokens, or passwords**).
2. Both of you set `SHORTMSG_RELAY` (e.g. in your shell or `.env`, see `.env.example`) to the relay URL you are using.
3. Each of you creates your own private local identity folder (`--id-dir ./my_id --print-qr`) and sends your friend **only the printed Contact QR JSON string** (your public key + `md5` address — never share `identity.json`).
4. One player starts with `--guest --peer-qr '<friend_qr>'` and the other starts with `--host --peer-qr '<friend_qr>' --game-id match-001`.
5. To swap in a newly trained `chess_weights.json` without recompiling, just pass `--weights /path/to/new_weights.json` (or set `CHESS_WEIGHTS_PATH`).
