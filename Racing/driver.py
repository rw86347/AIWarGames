#!/usr/bin/env python3
"""ncurses UDP driver client for the AI racing harness - FROZEN.

Protocol, handshake, heartbeat, camera reassembly, and ncurses UI in this file
are FROZEN. The driving policy lives in policy.py (function drive), which is
the only file a friend changes.

Examples:
    python3 driver.py --slot A --name MyBot
    python3 driver.py --slot B --name FriendBot --host 192.168.1.20 --port 47001
    python3 driver.py --slot A --no-curses
"""
import argparse
import curses
import importlib
import io
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P  # FROZEN
import policy         # <-- the neural net / driving policy (built-in fallback)

try:
    import numpy as np
except ImportError:
    np = None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ncurses UDP racing driver client (%s)" % P.PROTO)
    ap.add_argument("--slot", choices=["A", "B", "auto"], default="auto", help="which racer to drive (A=red, B=blue)")
    ap.add_argument("--name", default=None, help="display name shown in the GUI scoreboard and ncurses header")
    ap.add_argument("--host", default=P.DEFAULT_HOST, help="viewer host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT, help="viewer UDP port (default %d)" % P.DEFAULT_PORT)
    ap.add_argument("--no-curses", action="store_true", help="do not draw the ncurses UI")
    ap.add_argument("--status-file", default=None, help="write the latest UI state as JSON here")
    ap.add_argument("--log", default=None, help="append text status lines here")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds to keep the UI up after the race ends (0 = stay connected)")
    ap.add_argument("--keep-alive", action="store_true", help="stay connected across restarts / loops until q is pressed")
    ap.add_argument("--connect-timeout", type=float, default=30.0, help="seconds to wait for the viewer")
    ap.add_argument("--policy-module", default="policy", help="Python module with drive(observation). Default: policy")
    ap.add_argument("--weights", default=None, help="optional weights path passed to policy.load_weights(path)")
    # Test hook: pretend to speak another protocol version, to prove mismatches are rejected.
    ap.add_argument("--claim-version", type=int, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def decode_jpeg_rgb(raw):
    """Decode JPEG bytes to an HxWx3 uint8 RGB numpy array."""
    if np is None or not raw:
        return None
    try:
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    except Exception:
        pass
    try:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        surf = pygame.image.load(io.BytesIO(raw), "frame.jpg")
        arr = pygame.surfarray.array3d(surf)
        return np.transpose(arr, (1, 0, 2)).copy()
    except Exception:
        return None


class Driver:
    def __init__(self, args, pol_mod):
        self.args = args
        self.policy = pol_mod
        self.server = (args.host, args.port)
        self.sock = P.open_socket(timeout=0.05)
        self.slot = None
        self.name = (args.name or ("Driver-" + args.slot.upper()))[:24]
        self.status = "connecting"
        self.message = "sending hello to %s:%d" % self.server
        self.obs = None
        self.throttle = self.brake = self.steer = 0.0
        self.obs_count = 0
        self.hb_sent = 0
        self.rejected = False
        self.race_over = False
        self.version = P.PROTOCOL_VERSION if args.claim_version is None else args.claim_version
        self.proto = "%s/%d" % (P.PROTOCOL_NAME, self.version)
        self.welcome = None
        self.cam_parts = {}
        self.cam_need = {}
        self.images = {c: None for c in P.CAM_IDS}
        self.image_frame = None
        self.images_complete = 0
        self.dead_logged = False
        self.pending_obs = None
        self.pending_obs_at = None

    def log(self, text):
        if self.args.log:
            with open(self.args.log, "a") as f:
                f.write("%.3f %s\n" % (time.time(), text))

    def send(self, msg):
        try:
            self.sock.sendto(P.encode(msg), self.server)
        except OSError as e:
            self.message = "send error: %s" % e

    def hello(self):
        msg = P.make(P.HELLO, role=self.args.slot, name=self.name)
        msg["proto"] = self.proto
        msg["v"] = self.version
        self.send(msg)

    def send_heartbeat(self):
        if self.slot is None or self.rejected:
            return
        self.hb_sent += 1
        self.send(P.make(P.HEARTBEAT, slot=self.slot, name=self.name, ts=round(time.time(), 3)))

    def handle(self, msg):
        problem = P.version_problem(msg)
        mtype = msg.get("type")
        if mtype == P.REJECT:
            self.rejected = True
            self.status = "REJECTED"
            self.message = msg.get("reason") or problem or "rejected"
            self.log("REJECTED " + self.message)
            return
        if problem:
            self.status = "VERSION MISMATCH"
            self.message = problem
            self.log(problem)
            return
        if mtype == P.WELCOME:
            if self.slot is None:
                self.slot = msg.get("slot")
                self.welcome = msg
                self.status = "connected (waiting)"
                self.message = "ready as %s (%s) - heartbeat live" % (self.name, P.PROTO)
                self.log("WELCOME slot=%s name=%s proto=%s" % (self.slot, self.name, msg.get("proto")))
                self.send_heartbeat()
        elif mtype == P.CAM:
            self._add_cam_chunk(msg)
        elif mtype == P.OBS:
            self.pending_obs = msg
            self.pending_obs_at = time.time()
            self._maybe_drive(force=False)

    def _add_cam_chunk(self, msg):
        cam = msg.get("cam_id")
        if cam not in P.CAM_IDS:
            return
        try:
            frame_id = int(msg.get("frame_id"))
            idx = int(msg.get("chunk_idx"))
            count = int(msg.get("chunk_count"))
        except (TypeError, ValueError):
            return
        key = (frame_id, cam)
        parts = self.cam_parts.setdefault(key, {})
        parts[idx] = msg.get("data", "")
        self.cam_need[key] = count
        if len(parts) >= count and all(i in parts for i in range(count)):
            try:
                raw = P.join_camera_chunks([parts[i] for i in range(count)])
                img = decode_jpeg_rgb(raw)
            except Exception:
                img = None
            if img is not None:
                self.images[cam] = img
                self.image_frame = frame_id
                if all(self.images[c] is not None for c in P.CAM_IDS):
                    self.images_complete += 1
            self.cam_parts.pop(key, None)
            self.cam_need.pop(key, None)
        if len(self.cam_parts) > 32:
            for k in sorted(self.cam_parts)[:16]:
                self.cam_parts.pop(k, None)
                self.cam_need.pop(k, None)
        self._maybe_drive(force=False)

    def _images_ready_for(self, tick):
        if self.image_frame is None:
            return False
        if any(self.images[c] is None for c in P.CAM_IDS):
            return False
        return self.image_frame >= tick

    def _maybe_drive(self, force=False):
        msg = self.pending_obs
        if msg is None:
            return
        tick = msg.get("tick", 0) or 0
        waited = time.time() - (self.pending_obs_at or time.time())
        if not force and not self._images_ready_for(tick) and waited < 0.03:
            return
        self.pending_obs = None
        self._drive_obs(msg)

    def _drive_obs(self, msg):
        self.obs = msg
        self.obs_count += 1
        rstate = msg.get("race_state")
        if msg.get("eliminated") or msg.get("crashed"):
            self.race_over = rstate == "finished"
            self.status = "YOU DIED"
            if not self.dead_logged:
                self.dead_logged = True
                self.log("YOU DIED - ELIMINATED: " + str(msg.get("eliminated_detail") or msg.get("crash_reason")))
        elif rstate == "finished":
            self.race_over = True
            self.status = "race finished"
        elif rstate == "paused":
            self.race_over = False
            self.status = "PAUSED"
        elif rstate == "waiting":
            self.race_over = False
            self.dead_logged = False
            self.status = "connected (waiting)"
        else:
            self.dead_logged = False
            self.race_over = False
            self.status = "racing"

        obs = dict(msg)
        obs["images"] = {c: self.images[c] for c in P.CAM_IDS}
        obs["images_frame_id"] = self.image_frame
        obs["welcome"] = self.welcome
        if "physics" not in obs:
            obs["physics"] = {}
        try:
            t, b, st = self.policy.drive(obs)
        except Exception as e:
            t, b, st = 0.0, 0.0, 0.0
            self.message = "policy error: %s" % e
        if msg.get("eliminated") or msg.get("crashed"):
            t, b, st = 0.0, 0.0, 0.0
        self.throttle = P.clamp(t, 0.0, 1.0)
        self.brake = P.clamp(b, 0.0, 1.0)
        self.steer = P.clamp(st, -1.0, 1.0)
        self.send(P.make(
            P.ACTION, slot=self.slot, tick=msg.get("tick"),
            throttle=round(self.throttle, 4), brake=round(self.brake, 4),
            steer=round(self.steer, 4),
        ))

    def write_status(self):
        if not self.args.status_file:
            return
        o = self.obs or {}
        shapes = {}
        for c in P.CAM_IDS:
            im = self.images.get(c)
            shapes[c] = list(im.shape) if im is not None and hasattr(im, "shape") else None
        phys = o.get("physics") or {}
        data = {
            "slot": self.slot, "name": self.name, "status": self.status,
            "message": self.message, "proto": self.proto, "hb_sent": self.hb_sent,
            "throttle": self.throttle, "brake": self.brake, "steer": self.steer,
            "lap": o.get("lap"), "speed_kmh": o.get("speed_kmh"),
            "crashed": o.get("crashed"), "crashes": o.get("crashes"),
            "obs_count": self.obs_count, "race_state": o.get("race_state"),
            "image_shapes": shapes, "images_complete": self.images_complete,
            "physics_keys": sorted(phys.keys()),
            "welcome_has_physics": bool(self.welcome and self.welcome.get("physics")),
        }
        tmp = self.args.status_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.args.status_file)


# ---------------- ncurses UI ----------------

def bar(frac, width, fill="#"):
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "[" + fill * n + "-" * (width - n) + "]"


def steer_bar(steer, half):
    cells = ["-"] * (2 * half + 1)
    cells[half] = "|"
    n = int(round(abs(steer) * half))
    if steer < 0:
        for i in range(max(0, half - n), half):
            cells[i] = "<"
    elif steer > 0:
        for i in range(half + 1, min(2 * half + 1, half + 1 + n)):
            cells[i] = ">"
    return "[" + "".join(cells) + "]"


DEATH_QUOTE = "We regret to inform your family you died because you are a bad driver!"

BIG_FONT = {
    "Y": ["Y   Y", " Y Y ", "  Y  ", "  Y  ", "  Y  "],
    "O": [" OOO ", "O   O", "O   O", "O   O", " OOO "],
    "U": ["U   U", "U   U", "U   U", "U   U", " UUU "],
    "D": ["DDDD ", "D   D", "D   D", "D   D", "DDDD "],
    "I": ["IIIII", "  I  ", "  I  ", "  I  ", "IIIII"],
    "E": ["EEEEE", "E    ", "EEEE ", "E    ", "EEEEE"],
    " ": ["   ", "   ", "   ", "   ", "   "],
}


def big_text(text):
    rows = ["", "", "", "", ""]
    for ch in text:
        g = BIG_FONT.get(ch, BIG_FONT[" "])
        for i in range(5):
            rows[i] += g[i].replace(ch if ch != " " else "?", "#") + "  "
    return rows


def draw_death_banner(scr, d, colors, h, w):
    o = d.obs or {}
    red = colors["bad"] | curses.A_BOLD
    top = 4
    width = max(20, w - 2)
    border = "+" + "=" * (width - 2) + "+"
    def put(row, text, attr):
        if 0 <= row < h:
            x = max(0, (w - len(text)) // 2)
            try:
                scr.addnstr(row, x, text, max(0, w - x - 1), attr)
            except curses.error:
                pass
    # Blank every row the banner covers so the dashboard underneath cannot show through.
    for row in range(top, min(h, top + 16)):
        try:
            scr.addnstr(row, 0, " " * max(0, w - 1), max(0, w - 1))
        except curses.error:
            pass
    put(top, border, red)
    rows = big_text("YOU DIED")
    if w < 50:
        rows = ["Y O U   D I E D"]
    for i, line in enumerate(rows):
        put(top + 1 + i, line, red | curses.A_REVERSE if w >= 50 else red)
    y = top + 1 + len(rows)
    put(y, "***  E L I M I N A T E D   F R O M   T H E   R A C E  ***", red)
    put(y + 1, border, red)
    put(y + 2, DEATH_QUOTE, curses.A_BOLD | colors.get("steer", 0))
    detail = o.get("eliminated_detail") or ("Crashed (%s)" % (o.get("eliminated_reason") or o.get("crash_reason") or "collision"))
    put(y + 3, detail, red)
    at = o.get("eliminated_at_s")
    reason = o.get("eliminated_reason") or o.get("crash_reason") or "collision"
    put(y + 4, "Reason: %s%s" % (reason, ("   at race time %.1fs" % at) if isinstance(at, (int, float)) else ""), red)
    put(y + 5, "Gas 0%   Brake 0%   Steer 0.00   -   your inputs are ignored", curses.A_DIM)
    if o.get("race_state") == "finished":
        put(y + 6, "Race over.  Waiting for Restart...", curses.A_BOLD)
    else:
        put(y + 6, "You are out for the rest of this race.  Waiting for Restart...", curses.A_BOLD)
    put(y + 7, border, red)


def draw(scr, d, colors):
    scr.erase()
    h, w = scr.getmaxyx()
    if h < 12 or w < 38:
        scr.addnstr(0, 0, "Terminal too small", max(0, w - 1))
        scr.refresh()
        return
    o = d.obs or {}
    phys = o.get("physics") or {}
    who = d.slot or d.args.slot.upper()
    color_tag = "RED" if who == "A" else ("BLUE" if who == "B" else "")
    title = " DRIVER %s (%s)  [%s]  %s " % (who, color_tag, d.name, d.proto)
    title_attr = colors.get("slot_" + who, colors.get("slot", 0)) | curses.A_BOLD | curses.A_REVERSE
    scr.addnstr(0, 0, title.ljust(max(0, w - 1)), max(0, w - 1), title_attr)

    bad = d.status in ("REJECTED", "VERSION MISMATCH", "BOOM! CRASHED", "NO VIEWER", "YOU DIED")
    st_color = colors["bad"] if bad else (colors["steer"] if d.status == "PAUSED" else colors["ok"])
    hb = "LIVE (#%d)" % d.hb_sent if d.slot else "WAITING"
    scr.addnstr(1, 1, "Status: %-18s  HB: %s" % (d.status, hb), w - 2, st_color | curses.A_BOLD)
    scr.addnstr(2, 1, "Viewer: %s:%d" % d.server, w - 2)
    scr.addnstr(3, 1, d.message, w - 2)

    lap = o.get("lap", 0) or 0
    total = o.get("laps_total", 5) or 5
    spd = o.get("speed_kmh", 0.0) or 0.0
    tm = o.get("time_s", 0.0) or 0.0
    lon_g = phys.get("accel_long_g", 0.0) or 0.0
    lat_g = phys.get("accel_lat_g", 0.0) or 0.0
    crashes = o.get("crashes", 0) or 0
    scr.addnstr(5, 1, "Lap:   %d / %d      Race: %-10s  Crashes: %d" % (lap, total, o.get("race_state", "-"), crashes), w - 2)
    scr.addnstr(6, 1, "Speed: %6.1f km/h  LongG: %+.2f  LatG: %+.2f  t=%5.1fs" % (spd, lon_g, lat_g, tm), w - 2)

    bw = max(10, min(36, w - 22))
    scr.addnstr(8, 1, "GAS    %s %3d%%" % (bar(d.throttle, bw, "#"), round(d.throttle * 100)), w - 2, colors["gas"])
    scr.addnstr(9, 1, "BRAKE  %s %3d%%" % (bar(d.brake, bw, "#"), round(d.brake * 100)), w - 2, colors["brake"])
    half = max(4, bw // 2)
    side = "LEFT" if d.steer < -0.02 else ("RIGHT" if d.steer > 0.02 else "CENTRE")
    scr.addnstr(10, 1, "STEER  %s %+.2f %s" % (steer_bar(d.steer, half), d.steer, side), w - 2, colors["steer"])

    if o.get("crashed") or o.get("exploded"):
        reason = o.get("crash_reason") or "collision"
        scr.addnstr(12, 1, ">>> BOOM! CRASHED (%s) - RESPAWNING <<<" % reason, w - 2, colors["bad"] | curses.A_BOLD)
    elif h > 12:
        scr.addnstr(12, 1, "obs: %d   4-cam frames: %d   q = quit" % (d.obs_count, d.images_complete), w - 2, curses.A_DIM)
    if o.get("eliminated") or o.get("crashed"):
        draw_death_banner(scr, d, colors, h, w)
    scr.refresh()


def run_curses(scr, d):
    curses.curs_set(0)
    scr.nodelay(True)
    colors = {"ok": 0, "bad": 0, "gas": 0, "brake": 0, "steer": 0, "slot": 0}
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_RED, -1)
        curses.init_pair(3, curses.COLOR_CYAN, -1)
        curses.init_pair(4, curses.COLOR_YELLOW, -1)
        curses.init_pair(5, curses.COLOR_BLUE, -1)
        colors = {
            "ok": curses.color_pair(1),
            "bad": curses.color_pair(2),
            "gas": curses.color_pair(1),
            "brake": curses.color_pair(2),
            "steer": curses.color_pair(4),
            "slot_A": curses.color_pair(2),
            "slot_B": curses.color_pair(5),
            "slot": curses.color_pair(3),
        }
    return loop(d, lambda: draw(scr, d, colors), lambda: scr.getch())


def loop(d, redraw, getkey):
    start = time.time()
    last_hello = 0.0
    last_hb = 0.0
    end_seen = None
    last_draw = 0.0
    while True:
        now = time.time()
        if d.slot is None and not d.rejected and now - last_hello > 0.5:
            d.hello()
            last_hello = now
        if d.slot is not None and not d.rejected and now - last_hb >= P.HEARTBEAT_INTERVAL:
            d.send_heartbeat()
            last_hb = now
        if d.slot is None and not d.rejected and now - start > d.args.connect_timeout:
            d.status = "NO VIEWER"
            d.message = "no reply from %s:%d" % d.server
            d.rejected = True
        try:
            while True:
                data, _addr = d.sock.recvfrom(P.MAX_DATAGRAM)
                msg = P.decode(data)
                if msg is not None:
                    d.handle(msg)
        except (socket.timeout, BlockingIOError):
            pass
        d._maybe_drive(force=False)
        if now - last_draw > 0.05:
            redraw()
            d.write_status()
            last_draw = now
        k = getkey()
        if k in (ord("q"), ord("Q")):
            break
        if d.rejected:
            if end_seen is None:
                end_seen = now
            elif now - end_seen > d.args.hold:
                break
        if d.race_over and not d.args.keep_alive and d.args.hold > 0:
            if end_seen is None:
                end_seen = now
            elif now - end_seen > d.args.hold:
                break
        else:
            if not d.race_over:
                end_seen = None
        time.sleep(0.002)
    if d.slot is not None:
        d.send(P.make(P.BYE, slot=d.slot))
    d.write_status()
    return 2 if d.rejected else 0


def main(argv=None):
    args = parse_args(argv)
    pol_mod = policy
    if args.policy_module and args.policy_module != "policy":
        pol_mod = importlib.import_module(args.policy_module)
    if args.weights and hasattr(pol_mod, "load_weights"):
        pol_mod.load_weights(args.weights)
    d = Driver(args, pol_mod)
    if args.no_curses or not sys.stdout.isatty():
        state = {"dead": False}
        def plain_redraw():
            o = d.obs or {}
            dead = bool(o.get("eliminated") or o.get("crashed"))
            if dead and not state["dead"]:
                print("=" * 70)
                for line in big_text("YOU DIED"):
                    print(line)
                print("*** ELIMINATED FROM THE RACE ***")
                print(DEATH_QUOTE)
                print(o.get("eliminated_detail") or o.get("crash_reason"))
                print("Waiting for Restart...")
                print("=" * 70, flush=True)
            elif state["dead"] and not dead:
                print("Restart: back in the race.", flush=True)
            state["dead"] = dead
        code = loop(d, plain_redraw, lambda: -1)
        print("driver %s (%s): %s - %s" % (d.slot or args.slot, d.name, d.status, d.message))
    else:
        code = curses.wrapper(lambda scr: run_curses(scr, d))
    return code


if __name__ == "__main__":
    sys.exit(main())

