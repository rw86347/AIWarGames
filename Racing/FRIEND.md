# AI Racing Harness - Friend Guide

Welcome! You and Rodger race two AI drivers head-to-head around a closed 3D MetaDrive/Panda3D circuit (5 laps to win) with predetermined yellow traffic, real collision physics, and 3D explosions.

## The One Golden Rule: DO NOT CHANGE THE GUI OR HARNESS

The following files are **FROZEN** and must **never** be modified:
- `viewer.py` — 3D GUI, NASCAR scoreboard, heartbeat-gated Start/Pause/Restart controls, UDP server
- `scene3d.py` — Panda3D + MetaDrive 3D renderer (Red Ferrari A, Blue Ferrari B, Yellow traffic, 3D explosions)
- `sim.py` — closed-circuit physics, 5-lap counter, predetermined traffic, OBB collisions & explosions
- `protocol.py` — versioned UDP protocol (`raceharness/1`, `v=1`)
- `driver.py` — CLI driver process, UDP heartbeat sender, and live ncurses dashboard

**You only edit `policy.py`** (or pass `--policy-module your_module` to `driver.py`)!

## Quick Start

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Open 3 terminals:
   - **Terminal 1 (3D GUI Viewer — frozen):**
     ```bash
     python3 viewer.py
     ```
   - **Terminal 2 (Car A — Red Ferrari):**
     ```bash
     python3 driver.py --slot A --name "MyBot-A"
     ```
   - **Terminal 3 (Car B — Blue Ferrari):**
     ```bash
     python3 driver.py --slot B --name "MyBot-B"
     ```
3. **Start the race:**
   - The **START** button in `viewer.py` stays **locked/grayed out** until BOTH Driver A and Driver B are connected over UDP with a live heartbeat (`A: LIVE  B: LIVE`).
   - Once both heartbeats are green, click **START** (or press `S` / `Enter`).
   - Use **PAUSE/RESUME** (`Space`) and **RESTART** (`R`) at any time.

## Naming Your CLI Driver (`--name`)

Pass `--name "YourDriverName"` to `driver.py`:
```bash
python3 driver.py --slot B --name "TurboBot"
```
Your name is sent in the UDP `hello` and `heartbeat` packets and automatically appears on:
- the **NASCAR-style scoreboard** (`P1 [A] ...`, `P2 [B] ...`),
- your car's **3D windshield header**, and
- your **ncurses CLI header**.

## Writing Your Own AI (`policy.py`)

Implement a single function in `policy.py`:
```python
def drive(observation: dict) -> tuple[float, float, float]:
    """Return (throttle, brake, steer):
       throttle in [0, 1], brake in [0, 1], steer in [-1, 1] (-left, +right)."""
```

Your `observation` dictionary follows the **strict vision + own-car ego physics** rule (**no other-car ground truth** is ever sent over UDP):
- **Own-car ego physics & status (`observation["physics"]`):** `speed_ms`, `speed_kmh`, `accel_long_g`, `accel_lat_g`, `total_g`, `yaw_rate_rad_s`, `body_slip_angle_rad`, `wheel_grip_min`, `wheel_skid`, `jerk_long_mps3`, `jerk_lat_mps3`, `long_oscillation_mps2`, `lat_oscillation_mps2`, `throttle`, `brake`, `steer`, `offtrack`, `sliding`, `crashed`, `exploded`, `eliminated`, `crash_reason`, `crashes`, `lap`, `laps_total`.
- **No privileged opponent/traffic data:** Rival coordinates, traffic positions/speeds, and ground-truth track lookahead are intentionally excluded from UDP observations. Your AI must see other cars, blind spots, and corners purely from its cameras!
- **4 live 3D cameras (`observation["images"]`):** `front`, `left`, `right`, `rear` as 120x160x3 RGB `numpy.ndarray` frames (delivered over UDP as chunked JPEGs).

You can use any framework (PyTorch, ONNX, JAX, scikit-learn, C++ via ctypes, or pure Python) — `raceharness/1` is completely model-agnostic. See `PROTOCOL.md` for the exact wire spec.

## Collisions = Explosion + Elimination (no respawn)

- **Any** real collision with a yellow traffic car, the other racer (or its wreck), or a guardrail makes the car explode immediately, no matter how slow the hit is.
- The crashed car is **permanently eliminated** for the rest of that race: it stays stopped where it exploded, its throttle/brake/steer are ignored, and the scoreboard and windshield HUD show **DEAD / DNF**.
- If one car dies, the other keeps racing and can still win by completing the laps. If **both** cars die, the heat ends after the explosion, and the loop or **Restart** starts a fresh race.
- The dead driver's ncurses terminal shows a big red **YOU DIED** banner with the line "We regret to inform your family you died because you are a bad driver!" plus the crash reason, speed, and lap. The banner clears when the race is restarted.
