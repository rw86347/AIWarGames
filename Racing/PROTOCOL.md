# AI Racing Harness UDP Protocol (`raceharness/1`, `v=1`)

The protocol is **model-agnostic**, **version-checked**, and runs over UDP (default `127.0.0.1:47001`, configurable with `--host` / `--port`).

Every JSON datagram MUST include:
```json
{ "proto": "raceharness/1", "v": 1, "type": "..." }
```
Any `hello` with a mismatched `proto` or `v` is immediately rejected with a `reject` packet.

## Message Types

### 1. `hello` (CLI driver -> Viewer)
```json
{
  "proto": "raceharness/1",
  "v": 1,
  "type": "hello",
  "role": "A",
  "name": "NewWeights-S2"
}
```
- `role`: `"A"`, `"B"`, or `"auto"`.
- `name`: display name (up to 24 chars) shown on the NASCAR scoreboard, windshield header, and ncurses header.

### 2. `welcome` (Viewer -> CLI driver)
Confirms assigned `slot` (`"A"` or `"B"`), `laps`, `tick_hz`, `dt`, `track_length_m`, full `physics` constants dictionary, and `cameras` metadata (`["front", "left", "right", "rear"]`, `160x120`, `jpeg`, `chunked: true`).

### 3. `heartbeat` (CLI driver -> Viewer, every `0.30s`)
```json
{
  "proto": "raceharness/1",
  "v": 1,
  "type": "heartbeat",
  "slot": "A",
  "name": "NewWeights-S2"
}
```
The Viewer's **START** button is strictly locked until BOTH Driver A and Driver B have active UDP heartbeats within `HEARTBEAT_TIMEOUT = 2.0s`. If either driver drops its heartbeat while waiting, START locks back out.

### 4. `cam` (Viewer -> CLI driver, before each `obs`)
4 surround cameras (`front`, `left`, `right`, `rear`), 160x120 RGB encoded as JPEG and split into base64 chunks (`<= 1050` bytes raw per chunk):
```json
{
  "proto": "raceharness/1",
  "v": 1,
  "type": "cam",
  "slot": "A",
  "frame_id": 42,
  "cam_id": "front",
  "chunk_idx": 0,
  "chunk_count": 3,
  "codec": "jpeg",
  "w": 160,
  "h": 120,
  "data": "<base64>"
}
```

### 5. `obs` (Viewer -> CLI driver, 20 Hz)
Strict vision + own-car ego physics observation (**NO other-car coordinates, NO traffic list, NO ground-truth track lookahead**): `tick`, `time_s`, `race_state` (`"waiting"` | `"racing"` | `"paused"` | `"finished"`), `slot`, `lap`, `laps_total`, `finished`, `speed_mps`, `speed_kmh`, `offtrack`, `throttle`, `brake`, `steer`, `crashed`, `exploded`, `crash_reason`, `crashes`, `alive`, `eliminated`, `eliminated_reason`, `eliminated_detail`, `eliminated_at_s`, plus `physics` (`speed_ms`, `speed_kmh`, `accel_long_g`, `accel_lat_g`, `total_g`, `accel_long_mps2`, `accel_lat_mps2`, `yaw_rate_rad_s`, `body_slip_angle_rad`, `wheel_grip_min`, `wheel_skid`, `jerk_long_mps3`, `jerk_lat_mps3`, `long_oscillation_mps2`, `lat_oscillation_mps2`, `throttle`, `brake`, `steer`, `offtrack`, `sliding`, and elimination/lap status). All awareness of the road, corners, rival racer, and traffic cars MUST come from the 4 camera images (`front`, `left`, `right`, `rear`).

### 6. `action` (CLI driver -> Viewer)
```json
{
  "proto": "raceharness/1",
  "v": 1,
  "type": "action",
  "slot": "A",
  "tick": 42,
  "throttle": 0.72,
  "brake": 0.0,
  "steer": -0.14
}
```

### 7. `bye` / `reject`
Clean disconnect (`bye`) or version/slot error (`reject`).

## Elimination fields (added to obs, still raceharness/1 v=1)

Every obs (and its physics dict) now carries:
- alive (bool): false once this car has crashed.
- eliminated (bool): true once this car has crashed; stays true until the race is restarted.
- eliminated_reason (str): e.g. "hit traffic T3", "hit Car B", "hit guardrail".
- eliminated_detail (str): e.g. "Crashed into yellow traffic T3 at 54.2 km/h on Lap 2".
- eliminated_at_s (float or null): race time of the crash.

Any collision explodes and eliminates the car; there is no respawn. Actions from an eliminated driver are ignored. driver.py shows the YOU DIED banner while eliminated is true and clears it when a restarted race reports eliminated false. Older clients that ignore these fields keep working.
