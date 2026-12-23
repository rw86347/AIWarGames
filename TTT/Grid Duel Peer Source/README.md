# Grid Duel Peer (with Grok AI)

Native SwiftUI Tic-Tac-Toe for Apple silicon Macs running macOS 13 or newer. This version can play the Grok-trained neural network from `ttt_wargames` (`ttt_weights.json`) against a human or against another Mac over Bonjour.

## Build and play

With Xcode or the Apple command line tools installed, run `./build.command` in this folder. It creates a locally signed `Grid Duel Peer.app` beside the source folder (`~/Desktop/TTT/TTT/Grid Duel Peer.app`). Copy the app to both Macs and open it. Allow Local Network access when prompted. Choose Host a game on one Mac, then Join a game and the matching table on the other. Version 1.1 enables Apple peer-to-peer Wi-Fi on the listener, browser and connection. Keep Wi-Fi on, with both Macs nearby. They can also use the same local network. To test direct discovery, disconnect from the access point while leaving Wi-Fi enabled on both Macs. The OS chooses the route. For diagnostics filter Console by subsystem local.gridduel.mac and category Nearby. The first peer to connect gets the seat. There is no authentication or encryption.

## AI mode (no recompiling for new weights)

The **AI weights** panel is at the bottom of the window.

- **Automatic loading at launch.** The app looks for `ttt_weights.json` in this order:
  1. next to `Grid Duel Peer.app` (for example `~/Desktop/TTT/TTT/ttt_weights.json`)
  2. `~/Desktop/TTT/TTT/ttt_weights.json`
  3. the current working directory
- **Load Weights (.json)** opens a file picker for any `ttt_weights.json`. The new weights are used immediately, even in the middle of a match. No rebuild or restart is needed.
- **Reload** re-reads the currently loaded file. If `ttt_wargames` has auto-saved newer weights since launch, click Reload to use them.
- The panel shows the loaded file name and its `games_trained` count (hover to see the full path). If a file cannot be read or is not a valid weights file, the error is shown in red and the previously loaded weights stay in use.
- Accepted JSON layouts: `net_x` and `net_o`, each with `w1` as 40x9 nested rows or a flat 360-number list (row-major), `b1` (40 numbers), `w2` as 40 numbers or `[[40 numbers]]`, and `b2` as a number or `[number]`. `games_trained` is optional.

### Play against the AI on one Mac

1. Click **Play on this Mac**.
2. In the AI panel, tick **X is AI**, **O is AI**, or both. Neither ticked means two humans.
3. The AI waits about 0.25 s before each move so you can watch it. Squares are locked while the AI is to move.
4. Tick **Auto-rematch when the AI is playing** to have the AI start the next round about 1 s after a round ends.

### Compete over Bonjour against your friend's Mac

1. On your Mac, set **My Player** to **AI** (in the lobby, or at any time during the game).
2. One Mac chooses **Host a game**, and the other chooses **Join a game** and picks the table.
3. Whenever it is your Mac's turn, the AI plays after about 0.25 s and the move is sent to the other Mac exactly like a human move.
4. Turn on **Auto-rematch** on each AI Mac so the AIs keep playing round after round without anyone clicking Play again. Both sides still have to agree to a rematch, as in the original protocol.
5. Your friend's Mac can run the original Grid Duel Peer app, a human player, or its own AI. The network protocol is unchanged.

The host is X in odd rounds and O in even rounds. The AI uses `net_x` when it plays X and `net_o` when it plays O.

### How the AI picks a move

Same rules as `ttt_wargames.c`. Cells are numbered 0–8, row-major from the top left. For each empty cell the AI places its own mark there and scores the resulting board: +1 if that move wins, −1 if it loses, 0 if the board is full, otherwise the output of its 9 → 40 ReLU → 1 network on the board encoded as +1 for its own marks, −1 for the opponent's and 0 for empty. It plays the highest-scoring cell, and ties go to the lowest cell index.

## Protocol version 1

Bonjour advertises _gridduel._tcp in local. on a system-assigned TCP port. Each frame is one UTF-8 JSON object of at most 512 bytes followed by LF. Key order is irrelevant.

    {"type":"gridduel/1","round":0,"value":0}
    {"type":"move","round":1,"value":4}
    {"type":"again","round":1,"value":0}

Both peers send the greeting first. The host is X in odd rounds and O in even rounds. X always opens. A move names the current round and the cell (0–8, row-major from top left). Each peer validates moves, calculates results and tracks scores. After a win or draw both peers must send again for that round to advance. A disconnect ends the session. Reconnect by starting a new table.

## Tests

Run from this directory on a Mac with Local Network permission.

    swiftc Game.swift Tests.swift -o GridDuelTests
    ./GridDuelTests

The AI model lives in `Game.swift`, so this command still works unchanged. The tests check winning lines, invalid moves, a draw, loading `~/Desktop/TTT/TTT/ttt_weights.json`, alternate JSON layouts, rejection of a bad file, move parity with the Python/C reference on every reachable position (needs `parity_ref.txt` beside the tests; skipped if missing), tactical win/block positions, that the AI never loses from an empty board, Bonjour discovery, a TCP game between two local peers, rematch, disconnect, and an AI-vs-AI match over local Bonjour with auto-rematch.

`original-backup/` holds the unmodified sources from before the AI was added.
