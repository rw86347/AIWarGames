# Chess Duel Protocol (`chessduel/1`)

`chessduel/1` is a lightweight JSON-over-shortMSG protocol for playing verified chess matches between two players or two AIs (in C, Python, or any language) over Rodger Wilson's `shortMessage` relay.

---

## 1. Transport: Real `shortMessage` Relay

Every player has a local `shortMessage` identity folder containing `identity.json` (an RSA-4096 keypair whose address is `md5 = MD5(SPKI DER)`).

- **End-to-end encryption**: All messages are AES-256-GCM encrypted with an RSA-OAEP(SHA-256) wrapped key (handled automatically by the included `shortmessage` C and Python libraries).
- **Addressing**: Each player shares their Contact QR JSON string:
  ```json
  {"share":"contact","v":1,"contact":{"name":"Alice","md5":"<32-hex>","pub":"<base64-spki-der>"}}
  ```
  Once both players add each other's contact (via `add_contact_qr` / `sm_add_contact_qr`), they address each other by `md5`.
- **Relay HTTP API** (configured via `SHORTMSG_RELAY` or `--relay`, no server credentials or tokens required):
  - `POST /d/<hex16>/<hex12>.bin` — multipart/form-data fields `to=<recipient_md5>` and `file=<encrypted_blob_json>`
  - `GET /d/<mb16>/<mb12>.bin?wait=<seconds>` — long-poll mailbox (`h = sha256("mb:" + md5)`), returns JSON array of blob paths
  - `GET /d/<hex16>/<hex12>.bin` — download encrypted blob
  - `DELETE /d/<hex16>/<hex12>.bin` — delete collected blob
- **Coexistence with normal chat**: Any incoming shortMSG text that is not a JSON object with `"proto": "chessduel/1"` is silently ignored by the chess session, so you can share an inbox without interfering with other messages.

---

## 2. Message Envelope

Every chess message is a UTF-8 JSON object sent as the `text` of a 1:1 shortMSG message:

```json
{
  "proto": "chessduel/1",
  "game_id": "g-20261223-a1b2c3",
  "type": "<message_type>",
  ...
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `proto` | string | Yes | Always `"chessduel/1"` |
| `game_id` | string | Yes | Unique match identifier (alphanumeric/dash/underscore, max 63 chars) |
| `type` | string | Yes | One of: `challenge`, `accept`, `move`, `gameover`, `resign`, `rematch` |

---

## 3. Message Types

### `challenge` (Host -> Guest)
Sent by the challenger to start a new game.

```json
{
  "proto": "chessduel/1",
  "game_id": "match-001",
  "type": "challenge",
  "host_color": "white",
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "time_control": "none"
}
```

- `host_color`: `"white"`, `"black"`, or `"random"` (if `"random"`, the challenger resolves it or the acceptor assigns concrete colors in `accept`).
- `fen` *(optional)*: starting position in FEN. Defaults to standard chess startpos if omitted or empty.
- `time_control` *(optional)*: informational string (e.g. `"none"`, `"300+0"`, `"60+2"`).

### `accept` (Guest -> Host)
Confirms the match and locks in which `md5` plays White and which plays Black.

```json
{
  "proto": "chessduel/1",
  "game_id": "match-001",
  "type": "accept",
  "white": "<white_player_md5>",
  "black": "<black_player_md5>"
}
```

### `move` (Active Player -> Opponent)
Sent after applying a legal move to the local board.

```json
{
  "proto": "chessduel/1",
  "game_id": "match-001",
  "type": "move",
  "ply": 1,
  "uci": "e2e4",
  "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
}
```

- `ply`: 1-based half-move counter (`1` = White's first move, `2` = Black's first move, etc.). Duplicate or stale plies are ignored; out-of-order plies are rejected.
- `uci`: UCI coordinate move string:
  - Normal / capture: `"e2e4"`, `"g1f3"`
  - Castling (king move): `"e1g1"` (White O-O), `"e1c1"` (White O-O-O), `"e8g8"` (Black O-O), `"e8c8"` (Black O-O-O)
  - Promotion: `"e7e8q"`, `"a2a1n"` (lowercase `q`, `r`, `b`, `n`)
- `fen`: The sender's resulting FEN after applying `uci`.
  - **Verification rule**: The receiver validates `uci` against its own rules engine, applies it, and compares the resulting FEN's piece placement, side to move, castling rights, and en passant square (first 4 FEN fields, plus exact full FEN match) against `msg.fen`.
  - If the move is illegal or the board state desyncs, the receiver immediately sends `gameover` with `"reason": "illegal_move"` awarding the win to the non-offending side.

### `gameover` (Either Player -> Opponent)
Announces the end of the game.

```json
{
  "proto": "chessduel/1",
  "game_id": "match-001",
  "type": "gameover",
  "result": "1-0",
  "reason": "checkmate"
}
```

- `result`: `"1-0"` (White wins), `"0-1"` (Black wins), or `"1/2-1/2"` (Draw).
- `reason`: one of:
  - `"checkmate"`
  - `"stalemate"`
  - `"fifty_move"`
  - `"insufficient_material"`
  - `"threefold"`
  - `"resign"`
  - `"illegal_move"`
  - `"timeout"`

### `resign` (Player -> Opponent)
Voluntarily concedes the game. The opponent wins (`"0-1"` if White resigned, `"1-0"` if Black resigned).

```json
{
  "proto": "chessduel/1",
  "game_id": "match-001",
  "type": "resign"
}
```

### `rematch` (Either Player -> Opponent)
Requests a follow-up game with a new `game_id`.

```json
{
  "proto": "chessduel/1",
  "game_id": "match-001",
  "type": "rematch",
  "new_game_id": "match-002",
  "swap_colors": true
}
```

- `swap_colors`: if `true`, White and Black swap sides for `new_game_id`.

---

## 4. Board & Rules Parity

Both the C (`c/chess_rules.c`) and Python (`python/chess_duel/rules.py`) implementations enforce identical FIDE rules:
- Standard 8x8 board, full legal move generation (pins, checks, double checks, en passant discovered-check edge case)
- Castling rights & path/check verification
- En passant target square in FEN (set on double pawn push)
- Pawn promotion (`q`, `r`, `b`, `n`)
- Automatic terminal detection:
  - Checkmate (`1-0` / `0-1`)
  - Stalemate (`1/2-1/2`)
  - 50-move rule (`halfmove_clock >= 100`, `1/2-1/2`)
  - Insufficient material (K vs K, K+B vs K, K+N vs K, K+B vs K+B on same-colored squares) (`1/2-1/2`)
  - Threefold repetition (same board + side + castling + en passant seen 3 times) (`1/2-1/2`)
