#!/usr/bin/env python3
"""3D MetaDrive/Panda3D GUI viewer and race simulator for the AI racing harness - FROZEN.

THE FRIEND MUST NEVER CHANGE THIS FILE (or sim.py / scene3d.py / protocol.py).
The viewer owns the race: the closed circuit, 5-lap counting, predetermined
yellow traffic, real collision physics, 3D animated explosions, the NASCAR-style
scoreboard, heartbeat-gated Start/Pause/Restart controls, and the raceharness/1
UDP server.

Window layout:
    top             NASCAR-style live scoreboard + heartbeat lights + Start/Pause/Restart
    middle          3D bird's-eye view of the full closed circuit (Red A, Blue B, Yellow traffic)
    bottom-left     Driver A (RED) 3D windshield + Speedometer & G-forces panel
    bottom-right    Driver B (BLUE) 3D windshield + Speedometer & G-forces panel
"""
import argparse
import io
import json
import math
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P  # FROZEN
from sim import Race, DT, LAPS_TO_WIN, TRAFFIC_PLAN, DEFAULT_YELLOW_CARS, MAX_YELLOW_CARS, clamp_yellow_cars
from scene3d import Scene3D

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

CANVAS_W, CANVAS_H = 1200, 900
WIN_INIT_W, WIN_INIT_H = 1100, 825

SLOT_COLORS = {"A": (235, 55, 50), "B": (45, 125, 250)}
SLOT_BG = {"A": (70, 20, 22), "B": (20, 38, 76)}
TRAFFIC_COLOR = (240, 200, 40)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="3D AI Racing Harness viewer/simulator (%s) - FROZEN" % P.PROTO)
    ap.add_argument("--host", default=P.DEFAULT_HOST, help="address to bind (default 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT, help="UDP port (default %d)" % P.DEFAULT_PORT)
    ap.add_argument("--laps", type=int, default=LAPS_TO_WIN)
    ap.add_argument("--max-time", type=float, default=400.0, help="race timeout in race seconds")
    ap.add_argument("--wait-timeout", type=float, default=300.0, help="seconds to wait for both drivers (0 = forever)")
    ap.add_argument("--offscreen", action="store_true", help="render without a window (SDL dummy driver)")
    ap.add_argument("--fast", action="store_true", help="run faster than real time")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time multiplier when not --fast")
    ap.add_argument("--step-timeout", type=float, default=0.15, help="max seconds to wait for driver actions each step")
    ap.add_argument("--auto-start", action="store_true", help="automatically drop the green flag once both UDP heartbeats are live")
    ap.add_argument("--loop", action="store_true", help="after a race ends, start another 5-lap race")
    ap.add_argument("--window-pos", default=None, help="window position as x,y")
    ap.add_argument("--screenshot-dir", default=None)
    ap.add_argument("--screenshot-every", type=float, default=15.0, help="race seconds between screenshots")
    ap.add_argument("--log", default=None, help="JSON lines event log")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds to show checkered flag before looping/exiting")
    ap.add_argument("--yellow-cars", type=int, default=DEFAULT_YELLOW_CARS,
                    help="number of yellow traffic cars (0-%d, default %d); can also be set in the GUI before START. "
                         "A box truck, semi, pickup, motorcycle, bicycle and person are always added to the mix."
                         % (MAX_YELLOW_CARS, DEFAULT_YELLOW_CARS))
    return ap.parse_args(argv)


def _rgb_to_jpeg_bytes(arr, quality=58):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class Viewer:
    def __init__(self, args):
        self.args = args
        self.yellow_cars = clamp_yellow_cars(getattr(args, "yellow_cars", DEFAULT_YELLOW_CARS))
        self.race = Race(laps=args.laps, max_time=args.max_time, yellow_cars=self.yellow_cars)
        self.sock = P.open_socket(args.host, args.port, timeout=0.0)
        self.sock.setblocking(False)
        self.clients = {}        # slot -> addr
        self.names = {"A": "Driver-A", "B": "Driver-B"}
        self.heartbeats = {}     # slot -> wall time of last heartbeat/hello/action
        self.pending = set()
        self.rejections = []
        self.logf = open(args.log, "w") if args.log else None
        self.shots = []
        self.next_shot = 0.0
        self.traffic_trace = []
        self.paused = False
        self.finish_wall = None
        self.logged_events = 0
        self.explosion_shot_taken = False

        self.pg = None
        self.display = None
        self.screen = None
        self.fonts = {}
        self.scene = None
        self.mouse_canvas = (-1, -1)

        # Layout rects on 1200x900 canvas
        self.top_rect = None
        self.bird_rect = None
        self.wind_rect = {}
        self.gauge_rect = {}
        self.btn_rects = {}
        # Pre-race "Yellow cars" field (editable only while waiting for START)
        self.traffic_minus_rect = None
        self.traffic_field_rect = None
        self.traffic_plus_rect = None
        self.traffic_field_active = False
        self.traffic_field_text = ""

    def log(self, event, **kw):
        rec = {"wall": round(time.time(), 3), "event": event}
        rec.update(kw)
        if self.logf:
            self.logf.write(json.dumps(rec) + "\n")
            self.logf.flush()
        print(json.dumps(rec), flush=True)

    # ---------------- Heartbeat & Start Gate ----------------
    def is_live(self, slot, now=None):
        if slot not in self.clients:
            return False
        t = self.heartbeats.get(slot)
        if t is None:
            return False
        now = time.time() if now is None else now
        return (now - t) <= P.HEARTBEAT_TIMEOUT

    def both_live(self, now=None):
        now = time.time() if now is None else now
        return self.is_live("A", now) and self.is_live("B", now)

    def can_start(self, now=None):
        return self.race.state == "waiting" and self.both_live(now)

    def start_race(self):
        self._commit_traffic_field()
        if not self.can_start():
            return False
        self.paused = False
        self.finish_wall = None
        self.race.start()
        self.log("start", clients={s: list(a) for s, a in self.clients.items()}, names=dict(self.names),
                 yellow_cars=self.yellow_cars, traffic_kinds=[p["kind"] for p in self.race.traffic_plan])
        return True

    def toggle_pause(self):
        if self.race.state == "racing":
            self.paused = not self.paused
            self.log("pause" if self.paused else "resume", race_time=round(self.race.time, 2))

    def restart_race(self):
        self.race = Race(laps=self.args.laps, max_time=self.args.max_time, yellow_cars=self.yellow_cars)
        if self.scene is not None:
            self.scene.set_traffic_plan(self.race.traffic_plan)
        self.traffic_trace = []
        self.logged_events = 0
        self.next_shot = self.args.screenshot_every
        self.paused = False
        self.finish_wall = None
        self.log("restart", both_live=self.both_live())
        if self.both_live():
            self.race.start()
            self.log("start", clients={s: list(a) for s, a in self.clients.items()}, names=dict(self.names))

    # ---------------- Pre-race yellow-car count ----------------
    def set_yellow_cars(self, n):
        """Change the number of yellow traffic cars. Only allowed before START."""
        if self.race.state != "waiting":
            return False
        n = clamp_yellow_cars(n)
        if n == self.yellow_cars and len(self.race.traffic_plan) == len(self.race.traffic()):
            return True
        self.yellow_cars = n
        self.race = Race(laps=self.args.laps, max_time=self.args.max_time, yellow_cars=n)
        if self.scene is not None:
            self.scene.set_traffic_plan(self.race.traffic_plan)
        self.log("traffic_setup", yellow_cars=n, traffic_total=len(self.race.traffic_plan),
                 kinds=[p["kind"] for p in self.race.traffic_plan])
        return True

    def _commit_traffic_field(self):
        if self.traffic_field_active:
            if self.traffic_field_text.strip() != "":
                self.set_yellow_cars(self.traffic_field_text)
            self.traffic_field_active = False
            self.traffic_field_text = ""

    # ---------------- UDP ----------------
    def send(self, msg, addr):
        try:
            self.sock.sendto(P.encode(msg), addr)
        except OSError:
            pass

    def poll(self):
        now = time.time()
        while True:
            try:
                data, addr = self.sock.recvfrom(P.MAX_DATAGRAM)
            except (BlockingIOError, socket.timeout):
                return
            except OSError:
                return
            msg = P.decode(data)
            if msg is None:
                continue
            mtype = msg.get("type")
            problem = P.version_problem(msg)
            if problem:
                if mtype == P.HELLO:
                    self.send(P.make(
                        P.REJECT, reason=problem, expected_proto=P.PROTO,
                        expected_v=P.PROTOCOL_VERSION, got_proto=msg.get("proto"), got_v=msg.get("v"),
                    ), addr)
                    self.rejections.append({"addr": list(addr), "reason": problem})
                    self.log("reject", addr=list(addr), reason=problem)
                continue
            if mtype == P.HELLO:
                self.on_hello(msg, addr, now)
            elif mtype == P.HEARTBEAT:
                self.on_heartbeat(msg, addr, now)
            elif mtype == P.ACTION:
                self.on_action(msg, addr, now)
            elif mtype == P.BYE:
                slot = self.slot_of(addr)
                if slot:
                    self.log("bye", slot=slot)
                    self.clients.pop(slot, None)
                    self.heartbeats.pop(slot, None)

    def slot_of(self, addr):
        for s, a in self.clients.items():
            if a == addr:
                return s
        return None

    def on_hello(self, msg, addr, now):
        existing = self.slot_of(addr)
        if existing:
            self.heartbeats[existing] = now
            nm = str(msg.get("name") or "").strip()[:24]
            if nm:
                self.names[existing] = nm
            self.send(self.welcome(existing), addr)
            return
        role = msg.get("role", "auto")
        # Allow reclaiming a slot whose previous client went silent past heartbeat timeout
        for s in list(self.clients.keys()):
            if not self.is_live(s, now) and self.race.state == "waiting":
                self.clients.pop(s, None)
                self.heartbeats.pop(s, None)
        slot = None
        if role in P.SLOTS and role not in self.clients:
            slot = role
        else:
            free = [s for s in P.SLOTS if s not in self.clients]
            slot = free[0] if free else None
        if slot is None:
            self.send(P.make(P.REJECT, reason="race full: drivers A and B are already connected"), addr)
            self.log("reject", addr=list(addr), reason="race full")
            return
        self.clients[slot] = addr
        self.heartbeats[slot] = now
        nm = str(msg.get("name") or ("Driver-" + slot)).strip()[:24]
        self.names[slot] = nm or ("Driver-" + slot)
        self.send(self.welcome(slot), addr)
        self.log("connected", slot=slot, addr=list(addr), name=self.names[slot], proto=msg.get("proto"))

    def on_heartbeat(self, msg, addr, now):
        slot = self.slot_of(addr)
        if slot is None:
            return
        self.heartbeats[slot] = now
        nm = str(msg.get("name") or "").strip()[:24]
        if nm:
            self.names[slot] = nm

    def welcome(self, slot):
        phys = self.race.physics_constants()
        return P.make(
            P.WELCOME, slot=slot, laps=self.race.laps_to_win, tick_hz=int(round(1.0 / DT)),
            track_length_m=round(self.race.track.length, 2), dt=DT,
            physics=phys,
            cameras={"ids": list(P.CAM_IDS), "width": P.CAM_WIDTH, "height": P.CAM_HEIGHT,
                     "codec": "jpeg", "chunked": True},
        )

    def on_action(self, msg, addr, now):
        slot = self.slot_of(addr)
        if slot is None:
            return
        if msg.get("slot") not in (None, slot):
            return
        self.heartbeats[slot] = now
        self.race.set_action(
            slot, P.clamp(msg.get("throttle"), 0, 1), P.clamp(msg.get("brake"), 0, 1),
            P.clamp(msg.get("steer"), -1, 1),
        )
        self.pending.add(slot)

    def send_obs(self, include_cameras=True):
        eff_state = "paused" if (self.paused and self.race.state == "racing") else self.race.state
        for slot, addr in list(self.clients.items()):
            if include_cameras and self.scene is not None:
                self.send_cameras(slot, addr)
            obs = self.race.observation(slot)
            obs["race_state"] = eff_state
            self.send(P.make(P.OBS, **obs), addr)

    def send_cameras(self, slot, addr):
        frame_id = self.race.tick
        for cam_id in P.CAM_IDS:
            arr = self.scene.udp_camera_rgb(slot, cam_id)
            jpg = _rgb_to_jpeg_bytes(arr, quality=58)
            chunks = P.split_camera_chunks(jpg)
            for i, data in enumerate(chunks):
                self.send(P.make(
                    P.CAM, slot=slot, frame_id=frame_id, cam_id=cam_id,
                    chunk_idx=i, chunk_count=len(chunks), codec="jpeg",
                    w=P.CAM_WIDTH, h=P.CAM_HEIGHT, data=data,
                ), addr)

    # ---------------- Display & 3D Scene ----------------
    def init_display(self):
        if self.args.offscreen:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        if self.args.window_pos:
            os.environ["SDL_VIDEO_WINDOW_POS"] = self.args.window_pos
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.font.init()
        self.display = pygame.display.set_mode((WIN_INIT_W, WIN_INIT_H), pygame.RESIZABLE)
        self.screen = pygame.Surface((CANVAS_W, CANVAS_H))
        pygame.display.set_caption("AI Racing Harness 3D - %s" % P.PROTO)

        self.fonts = {
            "xs": pygame.font.SysFont("dejavusans", 12),
            "s":  pygame.font.SysFont("dejavusans", 14),
            "sb": pygame.font.SysFont("dejavusans", 14, bold=True),
            "m":  pygame.font.SysFont("dejavusans", 17, bold=True),
            "l":  pygame.font.SysFont("dejavusans", 24, bold=True),
            "xl": pygame.font.SysFont("dejavusans", 30, bold=True),
        }

        self.top_rect = pygame.Rect(0, 0, CANVAS_W, 112)
        self.bird_rect = pygame.Rect(10, 118, 1180, 380)
        self.wind_rect = {
            "A": pygame.Rect(10, 524, 585, 220),
            "B": pygame.Rect(605, 524, 585, 220),
        }
        self.gauge_rect = {
            "A": pygame.Rect(10, 748, 585, 142),
            "B": pygame.Rect(605, 748, 585, 142),
        }
        # Clickable GUI buttons on the top-right of the NASCAR scoreboard
        self.btn_rects = {
            "start":   pygame.Rect(888, 14, 96, 38),
            "pause":   pygame.Rect(992, 14, 96, 38),
            "restart": pygame.Rect(1096, 14, 94, 38),
        }

        self.scene = Scene3D(
            self.race.track, self.race.traffic_plan,
            bird_size=(self.bird_rect.w, self.bird_rect.h),
            wind_size=(self.wind_rect["A"].w, self.wind_rect["A"].h),
            udp_size=(P.CAM_WIDTH, P.CAM_HEIGHT),
        )

    def _rgb_to_surf(self, arr):
        # arr is (H, W, 3) uint8 RGB -> pygame expects (W, H, 3)
        return self.pg.surfarray.make_surface(arr.swapaxes(0, 1))

    def text(self, s, pos, font="s", color=(255, 255, 255), surf=None):
        img = self.fonts[font].render(s, True, color)
        (surf or self.screen).blit(img, pos)
        return img.get_width()

    def _best_lap(self, lap_times):
        if not lap_times:
            return None
        prev = 0.0
        best = None
        for t in lap_times:
            dt = t - prev
            prev = t
            if best is None or dt < best:
                best = dt
        return best

    def draw_scoreboard(self):
        pg = self.pg
        surf = self.screen
        now = time.time()
        snap = self.race.snapshot()
        pg.draw.rect(surf, (16, 18, 24), self.top_rect)
        pg.draw.line(surf, (60, 66, 82), (0, 111), (CANVAS_W, 111), 2)

        # ---- Left: NASCAR Flag Badge + Clock + Lap ----
        if self.race.state == "waiting":
            flag_txt, flag_bg, flag_fg = "WAITING", (180, 125, 20), (15, 15, 15)
        elif self.race.state == "finished":
            flag_txt, flag_bg, flag_fg = "CHECKERED", (235, 235, 235), (15, 15, 15)
        elif self.paused:
            flag_txt, flag_bg, flag_fg = "PAUSED", (220, 185, 25), (15, 15, 15)
        else:
            flag_txt, flag_bg, flag_fg = "GREEN FLAG", (36, 175, 72), (10, 15, 10)

        badge = pg.Rect(12, 12, 152, 34)
        pg.draw.rect(surf, flag_bg, badge, border_radius=5)
        pg.draw.rect(surf, (255, 255, 255), badge, 1, border_radius=5)
        lbl = self.fonts["m"].render(flag_txt, True, flag_fg)
        surf.blit(lbl, (badge.centerx - lbl.get_width() // 2, badge.centery - lbl.get_height() // 2))

        lead_lap = max(snap["racers"]["A"]["laps"], snap["racers"]["B"]["laps"])
        shown_lap = min(self.race.laps_to_win, lead_lap + (0 if self.race.state == "finished" else 1))
        self.text("LAP %d / %d" % (shown_lap, self.race.laps_to_win), (14, 52), "l", (255, 240, 130))
        self.text("TIME %6.1fs   %s" % (self.race.time, P.PROTO), (14, 84), "xs", (175, 185, 205))

        # ---- Center: NASCAR Live Standings Pylon (P1 / P2) ----
        L = self.race.track.length
        order = []
        for s in ("A", "B"):
            r = snap["racers"][s]
            prog = r["laps"] * L + r["s"]
            if r.get("eliminated"):
                prog -= 1e6   # dead cars rank below any live car
            order.append((prog, s, r))
        order.sort(key=lambda t: -t[0])
        lead_prog = order[0][0]

        pylon = pg.Rect(182, 8, 692, 96)
        pg.draw.rect(surf, (24, 27, 36), pylon, border_radius=6)
        pg.draw.rect(surf, (70, 78, 98), pylon, 1, border_radius=6)
        # Header row
        self.text("POS", (192, 13), "xs", (150, 160, 180))
        self.text("CAR / DRIVER", (232, 13), "xs", (150, 160, 180))
        self.text("LAP", (428, 13), "xs", (150, 160, 180))
        self.text("GAP", (482, 13), "xs", (150, 160, 180))
        self.text("SPEED", (566, 13), "xs", (150, 160, 180))
        self.text("BEST LAP", (646, 13), "xs", (150, 160, 180))
        self.text("BOOM", (728, 13), "xs", (150, 160, 180))
        self.text("UDP HB", (792, 13), "xs", (150, 160, 180))

        for row_i, (prog, slot, r) in enumerate(order):
            ry = 34 + row_i * 33
            row_rect = pg.Rect(188, ry, 680, 29)
            pg.draw.rect(surf, SLOT_BG[slot], row_rect, border_radius=4)
            pg.draw.rect(surf, SLOT_COLORS[slot], (188, ry, 6, 29), border_radius=2)

            self.text("P%d" % (row_i + 1), (200, ry + 5), "m", (255, 240, 140) if row_i == 0 else (210, 215, 225))
            sw = pg.Rect(232, ry + 5, 22, 19)
            pg.draw.rect(surf, SLOT_COLORS[slot], sw, border_radius=3)
            self.text(slot, (238, ry + 6), "sb", (255, 255, 255))
            self.text(self.names.get(slot, "Driver-" + slot)[:18], (260, ry + 5), "sb", (245, 245, 250))

            self.text("%d/%d" % (r["laps"], self.race.laps_to_win), (428, ry + 6), "sb", (255, 255, 255))
            if r.get("eliminated"):
                gap_s = "DEAD/DNF"
                gap_col = (255, 80, 70)
            elif row_i == 0:
                gap_s = "LEADER"
                gap_col = (120, 245, 140)
            else:
                d_m = max(0.0, lead_prog - prog)
                ref_v = max(12.0, order[0][2]["speed"], r["speed"])
                gap_s = "+%.2fs" % (d_m / ref_v)
                gap_col = (240, 200, 130)
            self.text(gap_s, (482, ry + 6), "sb", gap_col)
            self.text("%5.1f" % (r["speed"] * 3.6), (566, ry + 6), "sb", (235, 240, 250))
            bl = self._best_lap(r["lap_times"])
            self.text("%.1fs" % bl if bl is not None else "--", (646, ry + 6), "s", (200, 210, 230))
            bc = (255, 110, 60) if r["crashes"] > 0 else (150, 160, 175)
            self.text(str(r["crashes"]), (740, ry + 6), "sb", bc)

            live = self.is_live(slot, now)
            hb_col = (40, 205, 95) if live else (180, 125, 35)
            hb_txt = "LIVE" if live else "WAIT"
            pg.draw.circle(surf, hb_col, (798, ry + 14), 5)
            self.text(hb_txt, (809, ry + 6), "sb", hb_col)

        # ---- Right: Clickable START / PAUSE / RESTART + Heartbeat Status ----
        mx, my = self.mouse_canvas
        start_ok = self.can_start(now)
        pause_ok = self.race.state == "racing"
        restart_ok = self.both_live(now) or self.race.state != "waiting"

        btns = [
            ("start", "START", start_ok, (35, 165, 70), (50, 200, 90)),
            ("pause", "RESUME" if self.paused else "PAUSE", pause_ok, (195, 140, 25), (225, 170, 40)),
            ("restart", "RESTART", restart_ok, (60, 105, 195), (80, 130, 230)),
        ]
        for key, label, enabled, base_col, hov_col in btns:
            rect = self.btn_rects[key]
            hovered = enabled and rect.collidepoint(mx, my)
            col = hov_col if hovered else (base_col if enabled else (48, 52, 62))
            fg = (255, 255, 255) if enabled else (120, 126, 140)
            pg.draw.rect(surf, col, rect, border_radius=6)
            pg.draw.rect(surf, (230, 235, 245) if hovered else (90, 96, 112), rect, 2 if hovered else 1, border_radius=6)
            txt = self.fonts["sb"].render(label, True, fg)
            surf.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))

        # Heartbeat gate message right beneath buttons
        la, lb = self.is_live("A", now), self.is_live("B", now)
        if la and lb:
            gate_txt = "A: LIVE   B: LIVE   (Start unlocked)"
            gate_col = (95, 230, 130)
        else:
            gate_txt = "A: %s   B: %s   (Start locked)" % ("LIVE" if la else "WAIT", "LIVE" if lb else "WAIT")
            gate_col = (240, 175, 70)
        self.text(gate_txt, (888, 60), "xs", gate_col)
        self.text("Keys: S=Start  Space=Pause  R=Restart", (888, 82), "xs", (145, 155, 175))

    def draw_traffic_field(self):
        """Top-left overlay on the bird's-eye view: yellow-car count, editable before START."""
        pg = self.pg
        surf = self.screen
        rect = self.bird_rect
        waiting = self.race.state == "waiting"
        panel = pg.Rect(rect.x + 12, rect.y + 40, 392, 74)
        bg = pg.Surface(panel.size, pg.SRCALPHA)
        bg.fill((10, 12, 18, 205))
        surf.blit(bg, panel.topleft)
        pg.draw.rect(surf, (240, 200, 40), panel, 2, border_radius=6)
        self.text("YELLOW CARS", (panel.x + 12, panel.y + 9), "sb", (255, 225, 80))
        bx = panel.x + 128
        self.traffic_minus_rect = pg.Rect(bx, panel.y + 7, 30, 26)
        self.traffic_field_rect = pg.Rect(bx + 34, panel.y + 7, 52, 26)
        self.traffic_plus_rect = pg.Rect(bx + 90, panel.y + 7, 30, 26)
        mx, my = self.mouse_canvas
        for r_, label in ((self.traffic_minus_rect, "-"), (self.traffic_plus_rect, "+")):
            enabled = waiting
            hov = enabled and r_.collidepoint(mx, my)
            pg.draw.rect(surf, (95, 105, 130) if hov else ((55, 62, 80) if enabled else (38, 40, 48)), r_, border_radius=4)
            t = self.fonts["m"].render(label, True, (255, 255, 255) if enabled else (120, 126, 140))
            surf.blit(t, (r_.centerx - t.get_width() // 2, r_.centery - t.get_height() // 2 - 1))
        active = self.traffic_field_active and waiting
        pg.draw.rect(surf, (250, 250, 245), self.traffic_field_rect, border_radius=4)
        pg.draw.rect(surf, (255, 210, 40) if active else (120, 126, 140), self.traffic_field_rect, 2, border_radius=4)
        shown = self.traffic_field_text if active else str(self.yellow_cars)
        if active and int(time.time() * 2) % 2 == 0:
            shown += "|"
        t = self.fonts["m"].render(shown, True, (20, 20, 20))
        surf.blit(t, (self.traffic_field_rect.centerx - t.get_width() // 2, self.traffic_field_rect.centery - t.get_height() // 2))
        if waiting:
            self.text("click field, type, Enter" if not active else "Enter = set", (bx + 128, panel.y + 12), "xs", (200, 205, 220))
        else:
            self.text("(locked after START)", (bx + 128, panel.y + 12), "xs", (160, 165, 180))
        kinds = [p["kind"] for p in self.race.traffic_plan]
        others = len([k for k in kinds if k != "yellow_car"])
        self.text("+ %d always in the mix: box truck, semi, pickup," % others, (panel.x + 12, panel.y + 37), "xs", (220, 225, 235))
        self.text("motorcycle, bicycle, person   =  %d traffic total" % len(kinds), (panel.x + 12, panel.y + 54), "xs", (220, 225, 235))

    def draw_bird(self):
        pg = self.pg
        rect = self.bird_rect
        surf = self._rgb_to_surf(self.scene.birdseye_rgb())
        self.screen.blit(surf, rect.topleft)
        pg.draw.rect(self.screen, (75, 82, 100), rect, 2)
        self.draw_traffic_field()
        # Compact legend pill in top-left corner of bird's-eye
        pill = pg.Rect(rect.x + 8, rect.y + 8, 435, 24)
        pg.draw.rect(self.screen, (15, 18, 24), pill, border_radius=4)
        self.text("3D BIRD'S-EYE  |  A: RED   B: BLUE   TRAFFIC: YELLOW CARS + MIXED", (rect.x + 16, rect.y + 12), "xs", (235, 240, 250))
        if self.race.end_reason:
            msg = "RACE OVER: " + self.race.end_reason
            t = self.fonts["l"].render(msg, True, (255, 235, 120))
            if t.get_width() > rect.w - 56:
                t = self.fonts["m"].render(msg, True, (255, 235, 120))
            bw = min(rect.w - 24, max(420, t.get_width() + 36))
            bh = max(38, t.get_height() + 14)
            banner = pg.Rect(rect.centerx - bw // 2, rect.y + 12, bw, bh)
            pg.draw.rect(self.screen, (20, 22, 30), banner, border_radius=6)
            pg.draw.rect(self.screen, (255, 220, 80), banner, 2, border_radius=6)
            self.screen.blit(t, (banner.centerx - t.get_width() // 2, banner.centery - t.get_height() // 2))

    def draw_windshield_and_gauges(self, slot):
        pg = self.pg
        wrect = self.wind_rect[slot]
        grect = self.gauge_rect[slot]
        r = self.race.racers[slot]
        col = SLOT_COLORS[slot]
        cname = "RED" if slot == "A" else "BLUE"

        # Header above windshield
        self.text("DRIVER %s (%s)  -  %s" % (slot, cname, self.names.get(slot, "Driver-" + slot)),
                  (wrect.x + 4, wrect.y - 21), "sb", col)

        # 3D windshield camera image
        wsurf = self._rgb_to_surf(self.scene.windshield_rgb(slot))
        self.screen.blit(wsurf, wrect.topleft)

        # Crash / explosion HUD alert overlay
        if r.crashed or r.exploded:
            if r.crash_timer > 1.85:
                flash = pg.Surface(wrect.size, pg.SRCALPHA)
                alpha = int(140 * ((r.crash_timer - 1.85) / 0.55))
                flash.fill((255, 120, 30, max(0, min(180, alpha))))
                self.screen.blit(flash, wrect.topleft)
            box = pg.Rect(wrect.centerx - 165, wrect.y + 14, 330, 46)
            pg.draw.rect(self.screen, (150, 20, 15), box, border_radius=6)
            pg.draw.rect(self.screen, (255, 220, 80), box, 2, border_radius=6)
            if r.eliminated and r.crash_timer <= 1.2:
                t1 = self.fonts["m"].render("DEAD / DNF - ELIMINATED", True, (255, 90, 80))
            else:
                t1 = self.fonts["m"].render("BOOM! CRASHED", True, (255, 245, 120))
            t2 = self.fonts["xs"].render((r.eliminated_reason or r.crash_reason or "collision") + "  -  out for this race", True, (255, 230, 220))
            self.screen.blit(t1, (box.centerx - t1.get_width() // 2, box.y + 4))
            self.screen.blit(t2, (box.centerx - t2.get_width() // 2, box.y + 26))

        pg.draw.rect(self.screen, col, wrect, 2)

        # ---- Speedometer & G-forces panel directly under windshield ----
        pg.draw.rect(self.screen, (18, 20, 28), grect)
        pg.draw.rect(self.screen, col, grect, 2)

        # 1. Speedometer dial
        cx, cy, rad = grect.x + 74, grect.y + 72, 52
        pg.draw.circle(self.screen, (28, 30, 40), (cx, cy), rad)
        pg.draw.circle(self.screen, (190, 196, 210), (cx, cy), rad, 2)
        max_kmh = 180.0
        kmh = r.speed * 3.6
        for val in range(0, 181, 30):
            ang = math.radians(215 - 250 * (val / max_kmh))
            x1 = cx + math.cos(ang) * (rad - 9)
            y1 = cy - math.sin(ang) * (rad - 9)
            x2 = cx + math.cos(ang) * (rad - 2)
            y2 = cy - math.sin(ang) * (rad - 2)
            pg.draw.line(self.screen, (220, 225, 235), (x1, y1), (x2, y2), 2 if val % 60 == 0 else 1)
        ang = math.radians(215 - 250 * min(1.0, kmh / max_kmh))
        pg.draw.line(self.screen, col, (cx, cy),
                     (cx + math.cos(ang) * (rad - 12), cy - math.sin(ang) * (rad - 12)), 3)
        pg.draw.circle(self.screen, (245, 245, 250), (cx, cy), 4)
        self.text("%5.1f" % kmh, (cx - 24, cy + 16), "sb", (255, 255, 255))
        self.text("km/h", (cx - 16, cy + 33), "xs", (170, 178, 195))

        # 2. G-force ball
        gx, gy, gr = grect.x + 216, grect.y + 72, 50
        pg.draw.circle(self.screen, (26, 28, 38), (gx, gy), gr)
        pg.draw.circle(self.screen, (175, 182, 198), (gx, gy), gr, 2)
        pg.draw.circle(self.screen, (62, 66, 80), (gx, gy), int(gr * 0.67), 1)
        pg.draw.line(self.screen, (75, 80, 96), (gx - gr, gy), (gx + gr, gy), 1)
        pg.draw.line(self.screen, (75, 80, 96), (gx, gy - gr), (gx, gy + gr), 1)
        lon_g = r.accel_long / 9.81
        lat_g = r.accel_lat / 9.81
        tot_g = math.hypot(lon_g, lat_g)
        gscale = gr / 1.5
        bx = gx + max(-1.45, min(1.45, lat_g)) * gscale
        by = gy - max(-1.45, min(1.45, lon_g)) * gscale
        pg.draw.circle(self.screen, col, (int(bx), int(by)), 7)
        pg.draw.circle(self.screen, (255, 255, 255), (int(bx), int(by)), 7, 1)
        self.text("G-BALL", (gx - 22, grect.y + 6), "xs", (180, 188, 205))

        # 3. Digital G-forces + Gas/Brake/Steer bars
        tx = grect.x + 290
        self.text("Long G: %+.2f g" % lon_g, (tx, grect.y + 12), "sb", (245, 248, 255))
        self.text("Lat  G: %+.2f g" % lat_g, (tx, grect.y + 32), "sb", (245, 248, 255))
        self.text("Tot  G:  %.2f g   Grip: %.2f" % (tot_g, r.wheel_grip_min), (tx, grect.y + 52), "xs", (215, 215, 165))

        # Gas & Brake bars
        self.text("GAS", (tx, grect.y + 76), "xs", (175, 245, 185))
        pg.draw.rect(self.screen, (52, 56, 68), (tx + 52, grect.y + 77, 150, 12))
        pg.draw.rect(self.screen, (55, 215, 90), (tx + 52, grect.y + 77, int(150 * r.throttle), 12))
        self.text("%3d%%" % round(r.throttle * 100), (tx + 208, grect.y + 76), "xs", (210, 230, 215))

        self.text("BRAKE", (tx, grect.y + 96), "xs", (255, 180, 180))
        pg.draw.rect(self.screen, (52, 56, 68), (tx + 52, grect.y + 97, 150, 12))
        pg.draw.rect(self.screen, (235, 65, 60), (tx + 52, grect.y + 97, int(150 * r.brake), 12))
        self.text("%3d%%" % round(r.brake * 100), (tx + 208, grect.y + 96), "xs", (240, 200, 200))

        self.text("STEER %+.2f   Lap %d/%d" % (r.steer, r.laps, self.race.laps_to_win),
                  (tx, grect.y + 118), "xs", (235, 225, 160))

    def draw(self):
        self.scene.sync(self.race)
        self.screen.fill((12, 14, 18))
        self.draw_scoreboard()
        self.draw_bird()
        self.draw_windshield_and_gauges("A")
        self.draw_windshield_and_gauges("B")
        win = self.display.get_size()
        scaled = self.pg.transform.smoothscale(self.screen, win)
        self.display.blit(scaled, (0, 0))
        self.pg.display.flip()

    def screenshot(self, tag):
        if not self.args.screenshot_dir:
            return
        os.makedirs(self.args.screenshot_dir, exist_ok=True)
        full = os.path.join(self.args.screenshot_dir, "race_%s.png" % tag)
        self.pg.image.save(self.screen, full)
        self.shots.append(full)
        self.log("screenshot", tag=tag, file=os.path.basename(full))

    def _window_to_canvas(self, pos):
        w, h = self.display.get_size()
        if w <= 0 or h <= 0:
            return (-1, -1)
        return (int(pos[0] * CANVAS_W / w), int(pos[1] * CANVAS_H / h))

    def handle_events(self):
        if self.args.offscreen:
            return False
        pg = self.pg
        for e in pg.event.get():
            if e.type == pg.QUIT:
                return True
            if e.type == pg.MOUSEMOTION:
                self.mouse_canvas = self._window_to_canvas(e.pos)
            elif e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
                cp = self._window_to_canvas(e.pos)
                self.mouse_canvas = cp
                waiting = self.race.state == "waiting"
                if waiting and self.traffic_field_rect is not None and self.traffic_field_rect.collidepoint(cp):
                    self.traffic_field_active = True
                    self.traffic_field_text = ""
                    continue
                if waiting and self.traffic_minus_rect is not None and self.traffic_minus_rect.collidepoint(cp):
                    self._commit_traffic_field()
                    self.set_yellow_cars(self.yellow_cars - 1)
                    continue
                if waiting and self.traffic_plus_rect is not None and self.traffic_plus_rect.collidepoint(cp):
                    self._commit_traffic_field()
                    self.set_yellow_cars(self.yellow_cars + 1)
                    continue
                self._commit_traffic_field()
                if self.btn_rects["start"].collidepoint(cp):
                    self.start_race()
                elif self.btn_rects["pause"].collidepoint(cp):
                    self.toggle_pause()
                elif self.btn_rects["restart"].collidepoint(cp):
                    self.restart_race()
            elif e.type == pg.KEYDOWN:
                if self.traffic_field_active and self.race.state == "waiting":
                    if e.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_TAB):
                        self._commit_traffic_field()
                        continue
                    if e.key == pg.K_ESCAPE:
                        self.traffic_field_active = False
                        self.traffic_field_text = ""
                        continue
                    if e.key == pg.K_BACKSPACE:
                        self.traffic_field_text = self.traffic_field_text[:-1]
                        continue
                    ch = getattr(e, "unicode", "") or ""
                    if ch.isdigit() and len(self.traffic_field_text) < 2:
                        self.traffic_field_text += ch
                    continue
                if e.key == pg.K_ESCAPE:
                    return True
                elif e.key in (pg.K_s, pg.K_RETURN):
                    self.start_race()
                elif e.key == pg.K_SPACE:
                    self.toggle_pause()
                elif e.key == pg.K_r:
                    self.restart_race()
        return False

    # ---------------- Main Loop ----------------
    def run(self):
        self.init_display()
        self.log("listening", host=self.args.host, port=self.args.port, proto=P.PROTO, v=P.PROTOCOL_VERSION,
                 track_length_m=round(self.race.track.length, 2))
        t_open = time.time()
        self.next_shot = self.args.screenshot_every
        wall_prev = time.time()
        last_idle_obs = 0.0

        try:
            while True:
                now = time.time()
                self.poll()
                if self.handle_events():
                    break

                if self.race.state == "waiting":
                    if self.both_live(now) and self.args.auto_start:
                        self.start_race()
                        self.draw()
                        self.screenshot("t000")
                    elif self.args.wait_timeout > 0 and (now - t_open) > self.args.wait_timeout and not self.both_live(now):
                        self.log("abort", reason="both drivers did not connect with live heartbeat", connected=sorted(self.clients))
                        self.screenshot("no_drivers")
                        return 1
                    else:
                        if now - last_idle_obs > 0.25:
                            self.send_obs(include_cameras=False)
                            last_idle_obs = now
                        self.draw()
                        time.sleep(0.02)
                        continue

                if self.race.state == "racing":
                    if self.paused:
                        if now - last_idle_obs > 0.25:
                            self.send_obs(include_cameras=False)
                            last_idle_obs = now
                        self.draw()
                        time.sleep(0.02)
                        continue

                    self.pending = set()
                    # Ensure 3D frames reflect current state before sending cameras + obs
                    self.scene.sync(self.race)
                    self.send_obs(include_cameras=True)
                    t0 = time.time()
                    while True:
                        self.poll()
                        if all(s in self.pending for s in self.clients):
                            break
                        if time.time() - t0 > self.args.step_timeout:
                            break
                        time.sleep(0.0005 if self.args.fast else 0.001)

                    self.race.step()
                    if self.race.tick % 20 == 0:
                        self.traffic_trace.append({
                            "t": round(self.race.time, 2),
                            "traffic": [{k: round(c[k], 2) if isinstance(c[k], float) else c[k]
                                         for k in ("id", "s", "lateral", "x", "y")} for c in self.race.traffic()],
                        })
                    for ev in self.race.events[self.logged_events:]:
                        if ev["event"] != "contact":
                            detail = {k: v for k, v in ev.items() if k != "event"}
                            self.log("race_event", kind=ev["event"], **detail)
                    self.logged_events = len(self.race.events)

                    self.draw()
                    if self.race.explosions and not self.explosion_shot_taken:
                        self.screenshot("explosion")
                        self.explosion_shot_taken = True
                    if self.race.time >= self.next_shot:
                        self.screenshot("t%03d" % int(round(self.race.time)))
                        self.next_shot += self.args.screenshot_every

                    if not self.args.fast:
                        target = DT / max(0.01, self.args.speed)
                        spent = time.time() - wall_prev
                        if spent < target:
                            time.sleep(target - spent)
                    wall_prev = time.time()
                    continue

                if self.race.state == "finished":
                    if self.finish_wall is None:
                        self.finish_wall = now
                        for _ in range(3):
                            self.send_obs(include_cameras=False)
                            time.sleep(0.02)
                        self.draw()
                        self.screenshot("final")
                        snap = self.race.snapshot()
                        summary = {
                            "end_reason": self.race.end_reason,
                            "race_time": snap["time"],
                            "laps": {s: snap["racers"][s]["laps"] for s in P.SLOTS},
                            "lap_times": {s: snap["racers"][s]["lap_times"] for s in P.SLOTS},
                            "contacts": {s: snap["racers"][s]["contacts"] for s in P.SLOTS},
                            "crashes": {s: snap["racers"][s]["crashes"] for s in P.SLOTS},
                            "actions_received": {s: self.race.racers[s].actions_received for s in P.SLOTS},
                            "connected": sorted(self.clients),
                            "names": dict(self.names),
                            "rejections": self.rejections,
                            "traffic_plan": self.race.traffic_plan,
                            "yellow_cars": self.yellow_cars,
                            "traffic_trace": self.traffic_trace,
                        }
                        self.log("summary", **summary)
                        if self.args.screenshot_dir:
                            with open(os.path.join(self.args.screenshot_dir, "summary.json"), "w") as f:
                                json.dump(summary, f, indent=2)
                    self.draw()
                    if now - self.finish_wall >= self.args.hold:
                        if self.args.loop:
                            self.restart_race()
                        else:
                            break
                    time.sleep(0.02)
        finally:
            if self.scene is not None:
                self.scene.destroy()
            if self.logf:
                self.logf.close()
        return 0


def main(argv=None):
    return Viewer(parse_args(argv)).run()


if __name__ == "__main__":
    sys.exit(main())

