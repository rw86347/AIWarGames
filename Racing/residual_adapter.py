"""Optional adapter for Rodger's MetaDrive residual RL checkpoints (s2 new vs s1 old).

This is NOT the friend's policy file and is NOT part of the frozen protocol.
The friend only edits policy.py. If torch or the checkpoint file is missing,
this adapter falls back seamlessly to policy.drive.
"""
import math

import policy

_model = None
_ctrl = {}
_failed = None
_prev_steer = 0.0
_prev_throttle = 0.0
_prev_lat_target = 0.0


def load_weights(path):
    global _model, _ctrl, _failed
    try:
        import torch
        import torch.nn as nn
    except Exception as e:
        _failed = "torch unavailable: %s" % e
        _model = None
        return False
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "state_dict" not in ck or int(ck.get("obs_dim", 0)) != 46:
            _failed = "not a 46-input residual checkpoint"
            _model = None
            return False

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor_net = nn.Sequential(nn.Linear(46, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
                self.actor_mean = nn.Linear(128, 2)

            def forward(self, x):
                return torch.tanh(self.actor_mean(self.actor_net(x)))

        net = Net()
        sd = {k: v for k, v in ck["state_dict"].items() if k.startswith("actor_")}
        net.load_state_dict(sd, strict=True)
        net.eval()
        _model = net
        _ctrl = dict(ck.get("ctrl_kwargs") or {})
        _failed = None
        return True
    except Exception as e:
        _failed = "could not load weights: %s" % e
        _model = None
        return False


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _vector(obs):
    p = obs.get("physics") or {}
    hw = float(p.get("half_w", 7.0))
    lat = float(p.get("lat", 0.0))
    # MetaDrive residual obs uses road_h - car_h; harness heading_err_rad is car_h - track_h.
    hdg_err_md = -float(p.get("heading_err_rad", 0.0))
    speed = float(p.get("speed_ms", 0.0))
    ego = [
        speed / 25.0,
        lat / max(hw, 1.0),
        (hw - lat) / 5.0,
        (hw + lat) / 5.0,
        hdg_err_md,
        math.sin(hdg_err_md),
        float(p.get("yaw_rate_rad_s", 0.0)),
        _clip(float(p.get("accel_lat_g", 0.0)), -2.0, 2.0),
        float(p.get("wheel_grip_min", 1.0)),
        _prev_lat_target / max(hw, 1.0),
        _prev_steer,
        _prev_throttle,
    ]
    kap_src = list(p.get("curvature_lookahead") or [])
    kap = [_clip(float(kap_src[i]) * 30.0, -2.5, 2.5) if i < len(kap_src) else 0.0 for i in range(8)]
    hdg_src = list(p.get("heading_lookahead") or [])
    hdg = [float(hdg_src[i]) if i < len(hdg_src) else 0.0 for i in range(6)]
    next_feats = [1.0, 0.0, 0.0, hw / 6.0]
    traffic = [0.0] * 16
    cars = []
    for n in p.get("nearby_cars") or []:
        ds = float(n.get("ds", 0.0))
        dlat = float(n.get("dlat", 0.0))
        dv = float(n.get("dv", 0.0))
        if -20.0 <= ds <= 105.0:
            prio = abs(ds) + (0.0 if ds >= -6.0 else 30.0)
            cars.append((prio, ds, dlat, dv))
    cars.sort()
    for slot, (_, ds, dlat, dv) in enumerate(cars[:4]):
        base = slot * 4
        traffic[base + 0] = _clip(ds / 100.0, -1.0, 1.2)
        traffic[base + 1] = _clip(dlat / 5.0, -2.0, 2.0)
        traffic[base + 2] = _clip(dv / 25.0, -1.5, 1.5)
        traffic[base + 3] = 1.0
    return ego + kap + hdg + next_feats + traffic


def drive(observation):
    global _prev_steer, _prev_throttle, _prev_lat_target
    if _model is None:
        return policy.drive(observation)
    if observation.get("race_state") != "racing" or observation.get("crashed"):
        return 0.0, 0.0, 0.0
    try:
        import torch
        vec = _vector(observation)
        with torch.no_grad():
            act = _model(torch.tensor(vec, dtype=torch.float32).unsqueeze(0))[0]
        u_lat = float(act[0])
        u_spd = float(act[1])
    except Exception:
        return policy.drive(observation)

    p = observation.get("physics") or {}
    hw = float(p.get("half_w", 7.0))
    lat = float(p.get("lat", 0.0))
    speed = float(p.get("speed_ms", 0.0))
    heading_err = float(p.get("heading_err_rad", 0.0))  # + = nose pointing left -> steer right (+)
    edge = float(_ctrl.get("edge_margin", 1.35))
    safe_hw = max(0.5, hw - edge)
    lat_target = _clip(u_lat, -1.0, 1.0) * safe_hw

    # Corridor-aware traffic avoidance (Stage 2 has traffic_base_planner=True; Stage 1 is older & more aggressive)
    has_traffic_planner = bool(_ctrl.get("traffic_base_planner", False))
    brake_for_car = 0.0
    if has_traffic_planner:
        blockers = []
        for n in p.get("nearby_cars") or []:
            ds = float(n.get("ds", -1.0))
            if 0.0 < ds < 42.0:
                blockers.append((ds, lat + float(n.get("dlat", 0.0)), float(n.get("speed", 0.0))))
        if blockers:
            best = None
            for cand in (-4.4, -2.2, 0.0, 2.2, 4.4):
                clr = 80.0
                for bds, olat, _ in blockers:
                    if abs(olat - cand) < 2.7:
                        clr = min(clr, bds)
                sc = clr - 0.12 * abs(cand - lat_target) - 0.08 * abs(cand - lat)
                if best is None or sc > best[0]:
                    best = (sc, cand, clr)
            lat_target = _clip(best[1], -safe_hw, safe_hw)
            if best[2] < 10.0 and speed > 8.0:
                brake_for_car = 0.65

    v_max = float(_ctrl.get("v_max_kmh", 84.0)) / 3.6 + (4.5 if has_traffic_planner else 1.5)
    a_lat = float(_ctrl.get("a_lat_base_g", 0.62)) * 9.81
    v_base = v_max
    for k in p.get("curvature_lookahead") or p.get("lookahead_curvature") or []:
        if abs(k) > 1e-4:
            v_base = min(v_base, math.sqrt(a_lat / abs(k)))
    v_target = _clip(v_base + u_spd * float(_ctrl.get("speed_res_ms", 7.5)) * 0.6, 8.0, v_max)

    # Steering: positive steer = right. heading_err > 0 (nose left) -> +steer. lat > lat_target -> +steer.
    steer = 1.55 * heading_err + 0.13 * (lat - lat_target)
    ahead = p.get("lookahead_heading_error") or observation.get("lookahead_heading_error") or []
    if len(ahead) >= 2:
        steer -= 0.50 * float(ahead[1])
    steer = _clip(steer, -1.0, 1.0)

    err = v_target - speed
    if brake_for_car > 0.0:
        throttle_signed = -brake_for_car
    elif err >= 0.0:
        throttle_signed = _clip(0.35 + 0.22 * err, 0.0, 1.0)
    else:
        throttle_signed = -_clip(0.18 * abs(err), 0.0, 1.0)
    throttle = max(0.0, throttle_signed)
    brake = max(0.0, -throttle_signed)
    if p.get("offtrack"):
        brake = 0.0
        throttle = max(throttle, 0.8)
        steer = _clip(1.3 * heading_err + 0.22 * lat, -1.0, 1.0)
    _prev_steer = steer
    _prev_throttle = throttle_signed
    _prev_lat_target = lat_target
    return throttle, brake, steer

