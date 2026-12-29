"""Driving policy for the ncurses driver client.

=====================================================================
 THIS IS THE ONLY FILE THE FRIEND MAY CHANGE.
 Put your neural net here. Keep the function signature:

     drive(observation) -> (throttle, brake, steer)

 observation : dict sent by the viewer (see PROTOCOL.md, "Observation")
               observation["physics"] holds the physics telemetry
               observation["images"] holds RGB numpy arrays:
                   {"front": ..., "left": ..., "right": ..., "rear": ...}
               observation["welcome"] holds the handshake constants
 throttle    : 0.0 .. 1.0   gas pedal
 brake       : 0.0 .. 1.0   brake pedal
 steer       : -1.0 .. 1.0  negative = left, positive = right

 You may add helper functions, load weight files placed next to this file,
 and import libraries. Do not change protocol.py or the UDP / ncurses code
 in driver.py.

 The built-in driver below is a simple rule-based driver so the harness
 races with no external checkpoint.
=====================================================================
"""
import math

TARGET_SPEED = 34.0        # m/s on straights
LAT_GRIP = 7.5             # m/s^2 comfortable cornering


def _cars(obs):
    phys = obs.get("physics") or {}
    cars = phys.get("nearby_cars") or obs.get("neighbors") or []
    return cars


def drive(observation):
    obs = observation
    if obs.get("race_state") != "racing":
        return 0.0, 0.0, 0.0

    phys = obs.get("physics") or {}
    speed = float(phys.get("speed_ms", obs.get("speed_mps", 0.0)))
    lateral = float(phys.get("lat", obs.get("lateral_m", 0.0)))          # + = left of centre
    heading_error = float(phys.get("heading_err_rad", obs.get("heading_error", 0.0)))
    half = float(phys.get("half_w", (obs.get("track_width_m", 14.0) / 2.0)))
    curv = [abs(c) for c in (phys.get("lookahead_curvature") or obs.get("lookahead_curvature") or [0.0])]

    target = TARGET_SPEED
    for c in curv:
        if c > 1e-4:
            target = min(target, math.sqrt(LAT_GRIP / c))
    target = max(10.0, target)

    # Choose a lateral lane that is clear of slower cars ahead.
    want_lateral = 0.0
    brake_for_car = 0.0
    blockers = []
    for n in _cars(obs):
        ds = n.get("ds", n.get("forward_m", -1.0))
        dlat = n.get("dlat")
        if dlat is None:
            dlat = n.get("left_m", 0.0)
        if 0.0 < ds < 38.0:
            blockers.append((ds, dlat, n.get("speed", n.get("speed_mps", 0.0)), n.get("dv", 0.0)))
    blockers.sort()

    if blockers:
        ds, dlat, osp, dv = blockers[0]
        other_lat = lateral + dlat
        # candidate lanes: left, centre, right
        lanes = [4.2, 0.0, -4.2]
        best = None
        for lane in lanes:
            clear = 80.0
            for bds, bdlat, bspd, bdv in blockers:
                olat = lateral + bdlat
                if abs(olat - lane) < 2.6:
                    clear = min(clear, bds)
            score = clear - 0.15 * abs(lane - lateral)
            if best is None or score > best[0]:
                best = (score, lane, clear)
        want_lateral = best[1]
        # brake only if the chosen lane is still blocked and very close
        if best[2] < 9.0 and speed > 6.0:
            brake_for_car = 0.7
        elif best[2] < 14.0 and speed > osp + 2.0:
            brake_for_car = 0.25

    limit = max(1.0, half - 1.6)
    want_lateral = max(-limit, min(limit, want_lateral))

    # positive steer = right
    # heading_error > 0 means nose points left of the track, so steer right
    # lateral > want means we are left of the desired lane, so steer right
    steer = 1.5 * heading_error + 0.12 * (lateral - want_lateral)
    ahead = phys.get("lookahead_heading_error") or obs.get("lookahead_heading_error") or []
    if len(ahead) >= 2:
        steer -= 0.55 * ahead[1]
    steer = max(-1.0, min(1.0, steer))

    throttle, brake = 0.0, 0.0
    if speed < target - 0.5:
        throttle = min(1.0, 0.4 + 0.12 * (target - speed))
    elif speed > target + 1.0:
        brake = min(1.0, 0.12 * (speed - target))
    if brake_for_car > 0.0:
        throttle = 0.0
        brake = max(brake, brake_for_car)
    if obs.get("offtrack") or phys.get("offtrack"):
        # Grass slows the car; keep enough throttle to drive back on.
        brake = 0.0
        throttle = max(throttle, 0.85)
        # Steer back toward the centre line.
        steer = max(-1.0, min(1.0, 1.2 * heading_error + 0.22 * lateral))

    return throttle, brake, steer
