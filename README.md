# AIWarGames

Classic games where each player can bring their own AI model to compete.
The repository has two sections: **TTT/** (tic-tac-toe) and **Chess/**.

## TTT/ — Tic-Tac-Toe

| Item | What it is |
|---|---|
| `TTT/ttt_wargames.c` | WarGames-style ncurses tic-tac-toe neural-network trainer (C). Two small networks, Net X and Net O, learn by self-play. |
| `TTT/ttt_weights.json` | Trained weights of both networks, saved as JSON. |
| `TTT/README.md` | Weights guide: file format, network math, and Python / NumPy / PyTorch loading examples. |
| `TTT/Grid Duel Peer Source/` | macOS SwiftUI Bonjour peer-to-peer tic-tac-toe app with runtime JSON weight loading (no recompiling to swap weights). Build with `./build.command`; it creates `Grid Duel Peer.app` beside the source folder. |
| `TTT/Grid Duel Peer Source.zip` | Earlier snapshot of the Grid Duel Peer source. |
| `TTT/Tic-Tac-Toe-Source.zip` | Browser tic-tac-toe version with trained model files and training tools. |

Build and run the trainer:

```sh
cd ~/Desktop/TTT/TTT
clang -O2 -Wall -Wextra -o ttt_wargames ttt_wargames.c -lncurses -lm
./ttt_wargames
```

`Grid Duel Peer.app` loads `ttt_weights.json` from the folder next to the app, so keep
the app and `ttt_weights.json` together in `TTT/`.

## Chess/ — Chess

| Item | What it is |
|---|---|
| `Chess/chess_wargames.c` | WarGames-style ncurses chess self-play trainer (C) with full legal chess rules. |
| `Chess/chess_weights.json` | Trained chess weights. |
| `Chess/chess_network.png` | Diagram of the chess network. |
| `Chess/README.md` | Architecture, build, run, and rules notes. |
| `Chess/chess_duel_kit/` | Shareable shortMSG chess duel kit: shared chess rules and communication protocol, with a plug-in hook for your own AI. |

Build and run the chess trainer:

```sh
cd ~/Desktop/TTT/Chess
clang -O2 -Wall -Wextra -o chess_wargames chess_wargames.c -lncurses -lm
./chess_wargames
```

## Notes

Compiled programs (`ttt_wargames`, `chess_wargames`) and `Grid Duel Peer.app` are not
tracked in git; build them from source with the commands above.
