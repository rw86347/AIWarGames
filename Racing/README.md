# AIWarGames — Racing (3D MetaDrive/Panda3D Harness)

Three-process Python AI racing harness:
1. **`viewer.py`** *(FROZEN)* — 3D MetaDrive/Panda3D GUI with NASCAR-style scoreboard, heartbeat-gated Start/Pause/Restart controls, 3D bird's-eye circuit view, Driver A (Red Ferrari) & Driver B (Blue Ferrari) 3D windshield cameras + speedometer/G-force gauges, predetermined Yellow traffic, real OBB collision physics + 3D animated explosions, and `raceharness/1` UDP server.
2. **`driver.py --slot A --name ...`** *(FROZEN)* — CLI driver process with UDP heartbeats and live ncurses bar-graph dashboard (gas, brake, steer, speed, G-forces, crash alert).
3. **`driver.py --slot B --name ...`** *(FROZEN)* — Second CLI driver process.

See [`FRIEND.md`](FRIEND.md) to build your own AI driver in `policy.py`, and [`PROTOCOL.md`](PROTOCOL.md) for the `raceharness/1` UDP wire protocol.

### Demo Launch (MetaDrive Residual RL Weights)
```bash
./run_weights_race.sh
```
- **Car A (Red):** `NewWeights-S2` (`checkpoints/residual_rl_s2/best_val.pt`)
- **Car B (Blue):** `OldWeights-S1` (`checkpoints/residual_rl_s1/best_val.pt`)

**Collisions are fatal:** any hit with traffic, the other car, or a guardrail explodes and permanently eliminates that car (DEAD / DNF, no respawn). The dead driver's terminal shows a big YOU DIED banner until Restart.
