# Chess — AIWarGames

This directory contains the shared Chess rules/protocol kit and the native macOS **Chess Duel** GUI.

> **Competition Rules:** Do **not** modify `chess_duel_kit/` (the shared chess rules engine or the `chessduel/2` + `shortMessage` communication layer). Both players must use the exact same rules and wire protocol so any AI can play any other AI fairly.

## Contents

- **`chess_duel_kit/`** — Shared C and Python chess rules engine (`chess_rules`), `chessduel/2` wire protocol, and encrypted `shortMessage` relay transport. See [`chess_duel_kit/README.md`](chess_duel_kit/README.md) and [`chess_duel_kit/PROTOCOL.md`](chess_duel_kit/PROTOCOL.md).
- **`Chess Duel Source/`** — Native macOS 13+ SwiftUI app with Staunton piece icons, **This Mac**, **Local Bonjour** (`_chessduel._tcp`), encrypted **shortMSG** (with automatic Bonjour → shortMSG fallback), QR contact exchange, and runtime-loadable model weights (`chess_weights.json`). Build with `./build.command` and run tests with `./test.command`.

## Public Model Interface (`chess_weights.json`)

To plug a model into **Chess Duel.app** or the example bots in `chess_duel_kit/`, provide a runtime `chess_weights.json` file matching the standard `773 -> 64 ReLU -> 1` dual-network JSON schema (White afterstate network + Black afterstate network). Training code and trained weight files are kept private and gitignored.
