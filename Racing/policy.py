"""Driving policy for the ncurses driver client.

=====================================================================
 THIS IS THE ONLY FILE THE FRIEND MAY CHANGE.
 Put your neural net here. Keep the function signature:

     drive(observation) -> (throttle, brake, steer)

 STRICT VISION + EGO PHYSICS RULE:
   observation["images"]  : 4 RGB numpy arrays (120x160x3 uint8):
                            {"front": ..., "left": ..., "right": ..., "rear": ...}
   observation["physics"] : own-car ego physics & status ONLY (speed, G-forces,
                            yaw rate, wheel grip/skid, jerk, offtrack, throttle,
                            brake, steer, lap, crashed/eliminated).
                            NO other-car coordinates or ground-truth traffic info!
   observation["welcome"] : handshake physics constants

 Returns:
   throttle : 0.0 .. 1.0   gas pedal
   brake    : 0.0 .. 1.0   brake pedal
   steer    : -1.0 .. 1.0  negative = left, positive = right

 The built-in driver below is a simple vision-only starter fallback that
 follows the grey asphalt in the front camera and brakes if another car
 fills the center of the windshield. Replace it with your neural network.
=====================================================================
"""
try:
    import numpy as np
except ImportError:
    np = None


def drive(observation):
    obs = observation
    if obs.get("race_state") != "racing":
        return 0.0, 0.0, 0.0
    if obs.get("eliminated") or obs.get("crashed"):
        return 0.0, 0.0, 0.0

    phys = obs.get("physics") or {}
    speed = float(phys.get("speed_ms", obs.get("speed_mps", 0.0)))
    imgs = obs.get("images") or {}
    front = imgs.get("front")

    if np is None or front is None:
        return (0.35 if speed < 10.0 else 0.0), 0.0, 0.0

    # Lower-middle band of the front camera shows the road immediately ahead
    h, w, _ = front.shape
    band = front[int(h * 0.56):int(h * 0.86), :, :].astype(np.float32)
    r, g, b = band[:, :, 0], band[:, :, 1], band[:, :, 2]

    # Asphalt is low-saturation grey; grass has high green relative to red/blue
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    asphalt = (sat < 32.0) & (r > 35.0) & (r < 170.0)
    col_weights = asphalt.mean(axis=0)
    total = float(col_weights.sum())

    if total > 1e-3:
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        road_center = float((col_weights * xs).sum() / total)
        steer = max(-1.0, min(1.0, road_center * 1.4))
    else:
        steer = 0.0

    # Check center corridor for bright yellow/red/blue car ahead
    mid = front[int(h * 0.48):int(h * 0.78), int(w * 0.34):int(w * 0.66), :].astype(np.float32)
    mr, mg, mb = mid[:, :, 0], mid[:, :, 1], mid[:, :, 2]
    car_mask = ((mr > 150) & (mg > 120) & (mb < 90)) | ((mr > 150) & (mg < 75) & (mb < 75)) | ((mb > 140) & (mr < 85))
    car_frac = float(car_mask.mean())

    if car_frac > 0.06:
        return 0.0, 1.0, steer

    target_speed = 16.0 * max(0.55, 1.0 - 0.8 * abs(steer))
    if speed < target_speed:
        return min(0.65, 0.25 + 0.08 * (target_speed - speed)), 0.0, steer
    return 0.0, min(0.5, 0.08 * (speed - target_speed)), steer
