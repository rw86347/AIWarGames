# Chess Duel (Native macOS App)

Native macOS 13+ SwiftUI Chess app linking directly against the **unmodified** shared FIDE rules engine and `shortMessage` / `chessduel/1` protocol library in `../chess_duel_kit/c/`.

## Features

- **Custom Staunton Chess Pieces** — High-contrast vector White ivory & Black obsidian pieces on warm maple/walnut squares with rank/file coordinates, legal-move dots, last-move highlight, check glow, Flip Board, and pawn promotion picker.
- **Three Play Modes (all using `chess_rules.c` & `chessduel/1`):**
  1. **This Mac** — Human vs Human, Human vs AI, or AI vs AI (with Auto-rematch).
  2. **Local Bonjour (`_chessduel._tcp`)** — Peer-to-peer Wi-Fi/LAN discovery and one-click matches (Human or AI).
  3. **shortMSG (Internet)** — Encrypted RSA-4096 + AES-256-GCM matches over the `shortMessage` relay, with built-in **QR Code Exchange** (render your Contact QR, Copy QR Text, Save QR PNG, Paste friend's QR JSON, or Import QR Image decoded via Apple Vision).
- **Runtime AI Weights** — Automatically loads `chess_weights.json` from beside `Chess Duel.app` (no recompile needed), with **Load Weights (.json)** and **Reload** controls.

## Build & Test

```sh
./build.command   # builds and ad-hoc signs ../Chess Duel.app
./test.command    # runs rules, weights, QR Vision round-trip, Bonjour AI, and encrypted shortMSG tests
```

Local `shortMessage` identities are stored outside the repository in `~/Library/Application Support/ChessDuel/identity/`.

