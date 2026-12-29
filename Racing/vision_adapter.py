"""Generic vision-only PyTorch inference adapter for AIWarGames/Racing.

Loads a trained 4-camera + ego-physics VisionRacerNet checkpoint (both stateless
Vision-S3 and recurrent GRU Vision-S4 checkpoints) via:
    python3 driver.py --slot A --name Vision-S4 --policy-module vision_adapter --weights /path/to/checkpoint.pt

Strictly vision + own-car ego physics:
  - Uses ONLY the 4 camera RGB images (front, left, right, rear), downsampled
    to the checkpoint's (W, H) and stacked over [t-4, t-2, t] (3 temporal frames).
  - Uses ONLY the 14 own-car ego physics scalars from observation["physics"].
  - Zero other-car ground truth, zero track lookahead.
"""
from collections import deque
import math
import os
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

CAM_IDS = ("front", "left", "right", "rear")
EGO_DIM = 14


def extract_ego_vec(obs):
    """Extract 14 strictly own-car ego physics scalars (NO other-car info)."""
    p = obs.get("physics") or {}
    speed = float(p.get("speed_ms", obs.get("speed_mps", 0.0)))
    lon_g = float(p.get("accel_long_g", 0.0))
    lat_g = float(p.get("accel_lat_g", 0.0))
    tot_g = float(p.get("total_g", math.hypot(lon_g, lat_g)))
    yaw_r = float(p.get("yaw_rate_rad_s", 0.0))
    grip = float(p.get("wheel_grip_min", 1.0))
    skid = float(p.get("wheel_skid", 0.0))
    j_lon = max(-2.0, min(2.0, float(p.get("jerk_long_mps3", 0.0)) / 50.0))
    j_lat = max(-2.0, min(2.0, float(p.get("jerk_lat_mps3", 0.0)) / 50.0))
    offtr = 1.0 if (p.get("offtrack") or obs.get("offtrack")) else 0.0
    slide = 1.0 if p.get("sliding") else 0.0
    thr = float(p.get("throttle", obs.get("throttle", 0.0)))
    brk = float(p.get("brake", obs.get("brake", 0.0)))
    st = float(p.get("steer", obs.get("steer", 0.0)))
    return np.array([
        speed / 45.0,
        lon_g / 2.0,
        lat_g / 2.0,
        tot_g / 2.5,
        yaw_r / 1.5,
        grip,
        skid,
        j_lon,
        j_lat,
        offtr,
        slide,
        thr,
        brk,
        st,
    ], dtype=np.float32)


def _resize_rgb(img, out_w, out_h):
    """Resize HxWx3 uint8 numpy RGB image to (out_h, out_w, 3) float32 in [0, 1]."""
    if img is None:
        return np.zeros((out_h, out_w, 3), dtype=np.float32)
    if img.shape[0] == out_h and img.shape[1] == out_w:
        return img.astype(np.float32) * (1.0 / 255.0)
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() * (1.0 / 255.0)
    t = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return t.squeeze(0).permute(1, 2, 0).numpy()


if nn is not None:
    class _CamEncoder(nn.Module):
        def __init__(self, in_ch, c1, c2, c3, out_ch):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, c1, kernel_size=5, stride=2, padding=2),
                nn.SiLU(inplace=True),
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c3, out_ch, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.AdaptiveAvgPool2d((3, 4)),
            )

        def forward(self, x):
            return self.net(x).flatten(1)


    class VisionRacerNet(nn.Module):
        """4-camera temporal-stack CNN + ego-physics MLP (+ optional GRU memory) -> (steer, throttle, brake)."""

        def __init__(self, stack_k=3, ego_dim=EGO_DIM, use_gru=False, gru_hidden=160):
            super().__init__()
            self.use_gru = bool(use_gru)
            self.gru_hidden = int(gru_hidden)
            in_ch = 3 * stack_k
            self.enc_front = _CamEncoder(in_ch, 24, 48, 64, 32)  # 32*3*4 = 384
            self.enc_left = _CamEncoder(in_ch, 16, 32, 48, 16)   # 16*3*4 = 192
            self.enc_right = _CamEncoder(in_ch, 16, 32, 48, 16)  # 16*3*4 = 192
            self.enc_rear = _CamEncoder(in_ch, 16, 32, 48, 16)   # 16*3*4 = 192
            self.ego_mlp = nn.Sequential(
                nn.Linear(ego_dim, 64),
                nn.LayerNorm(64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 64),
                nn.SiLU(inplace=True),
            )
            fused_dim = 384 + 192 * 3 + 64  # 1024
            if self.use_gru:
                self.fuse = nn.Sequential(
                    nn.Linear(fused_dim, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(inplace=True),
                    nn.Dropout(0.1),
                )
                self.gru = nn.GRU(input_size=256, hidden_size=self.gru_hidden, num_layers=1, batch_first=True)
                self.out_head = nn.Sequential(
                    nn.LayerNorm(self.gru_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(self.gru_hidden, 128),
                    nn.SiLU(inplace=True),
                    nn.Linear(128, 3),
                )
            else:
                self.head = nn.Sequential(
                    nn.Linear(fused_dim, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(inplace=True),
                    nn.Dropout(0.1),
                    nn.Linear(256, 128),
                    nn.SiLU(inplace=True),
                    nn.Linear(128, 3),
                )

        def _encode_flat(self, front, left, right, rear, ego):
            ff = self.enc_front(front)
            fl = self.enc_left(left)
            fr = self.enc_right(right)
            fb = self.enc_rear(rear)
            fe = self.ego_mlp(ego)
            return torch.cat([ff, fl, fr, fb, fe], dim=1)

        def step(self, front, left, right, rear, ego, h=None):
            """Single-step forward that works for both stateless and GRU models.
            Returns (steer, throttle, brake, h_next).
            """
            feat = self._encode_flat(front, left, right, rear, ego)
            if self.use_gru:
                z = self.fuse(feat).unsqueeze(1)  # (B, 1, 256)
                g_out, h_next = self.gru(z, h)    # (B, 1, H)
                out = self.out_head(g_out.squeeze(1))
            else:
                out = self.head(feat)
                h_next = None
            steer = torch.tanh(out[:, 0])
            throttle = torch.sigmoid(out[:, 1])
            brake = torch.sigmoid(out[:, 2])
            return steer, throttle, brake, h_next

        def forward_seq(self, front, left, right, rear, ego, h=None):
            """Sequence forward for (B, T, C, H, W) camera tensors and (B, T, ego_dim).
            Returns (steer, throttle, brake, h_next) with outputs shaped (B, T).
            """
            B, T = front.shape[:2]
            feat = self._encode_flat(
                front.reshape(B * T, *front.shape[2:]),
                left.reshape(B * T, *left.shape[2:]),
                right.reshape(B * T, *right.shape[2:]),
                rear.reshape(B * T, *rear.shape[2:]),
                ego.reshape(B * T, ego.shape[-1]),
            )
            if self.use_gru:
                z = self.fuse(feat).reshape(B, T, -1)
                g_out, h_next = self.gru(z, h)
                out = self.out_head(g_out.reshape(B * T, -1)).reshape(B, T, 3)
            else:
                out = self.head(feat).reshape(B, T, 3)
                h_next = None
            steer = torch.tanh(out[:, :, 0])
            throttle = torch.sigmoid(out[:, :, 1])
            brake = torch.sigmoid(out[:, :, 2])
            return steer, throttle, brake, h_next

        def forward(self, front, left, right, rear, ego, h=None):
            """Backward-compatible single-step forward returning (steer, throttle, brake)."""
            steer, throttle, brake, _ = self.step(front, left, right, rear, ego, h=h)
            return steer, throttle, brake


_MODEL = None
_DEVICE = None
_IMG_W = 64
_IMG_H = 48
_STACK_STRIDE = 2
_RING = deque(maxlen=5)
_GRU_H = None
_LAST_TICK = -1
_LAST_TIME = -1.0


def load_weights(path):
    global _MODEL, _DEVICE, _IMG_W, _IMG_H, _STACK_STRIDE, _GRU_H, _LAST_TICK, _LAST_TIME
    if torch is None:
        raise RuntimeError("PyTorch is required for vision_adapter")
    if not os.path.isabs(path) and not os.path.exists(path):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        if os.path.exists(alt):
            path = alt
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    _IMG_W = int(cfg.get("img_w", 64))
    _IMG_H = int(cfg.get("img_h", 48))
    _STACK_STRIDE = int(cfg.get("stack_stride", 2))
    stack_k = int(cfg.get("stack_k", 3))
    ego_dim = int(cfg.get("ego_dim", EGO_DIM))
    use_gru = bool(cfg.get("use_gru", False))
    gru_hidden = int(cfg.get("gru_hidden", 160))
    model = VisionRacerNet(stack_k=stack_k, ego_dim=ego_dim, use_gru=use_gru, gru_hidden=gru_hidden)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.to(_DEVICE)
    _MODEL = model
    _RING.clear()
    _GRU_H = None
    _LAST_TICK = -1
    _LAST_TIME = -1.0
    return True


def reset_history():
    global _GRU_H, _LAST_TICK, _LAST_TIME
    _RING.clear()
    _GRU_H = None
    _LAST_TICK = -1
    _LAST_TIME = -1.0


def _stack_ring():
    items = list(_RING)
    n = len(items)
    idx2 = n - 1
    idx1 = max(0, n - 1 - _STACK_STRIDE)
    idx0 = max(0, n - 1 - 2 * _STACK_STRIDE)
    picks = (items[idx0], items[idx1], items[idx2])
    out = {}
    for c in CAM_IDS:
        arr = np.concatenate([np.transpose(p[c], (2, 0, 1)) for p in picks], axis=0)
        out[c] = torch.from_numpy(arr).unsqueeze(0).to(_DEVICE)
    return out


def drive(observation):
    global _GRU_H, _LAST_TICK, _LAST_TIME
    obs = observation
    rstate = obs.get("race_state")
    tick = int(obs.get("tick", 0) or 0)
    race_time = float(obs.get("time_s", 0.0) or 0.0)
    if rstate != "racing":
        if rstate == "waiting":
            reset_history()
        return 0.0, 0.0, 0.0
    if obs.get("eliminated") or obs.get("crashed"):
        return 0.0, 0.0, 0.0
    if _MODEL is None:
        return 0.0, 0.0, 0.0

    if tick <= 1 or tick < _LAST_TICK or race_time < _LAST_TIME - 0.5:
        _RING.clear()
        _GRU_H = None
    _LAST_TICK = tick
    _LAST_TIME = race_time

    imgs = obs.get("images") or {}
    frame = {c: _resize_rgb(imgs.get(c), _IMG_W, _IMG_H) for c in CAM_IDS}
    _RING.append(frame)

    stacked = _stack_ring()
    ego = torch.from_numpy(extract_ego_vec(obs)).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        steer, throttle, brake, _GRU_H = _MODEL.step(
            stacked["front"], stacked["left"], stacked["right"], stacked["rear"], ego, h=_GRU_H
        )
    st = float(steer.item())
    th = float(throttle.item())
    br = float(brake.item())
    # Mutual exclusion guard: when braking, zero throttle; suppress tiny brake residue on gas
    if br > 0.35:
        th = 0.0
    elif th > 0.35 and br < 0.10:
        br = 0.0
    return th, br, st
