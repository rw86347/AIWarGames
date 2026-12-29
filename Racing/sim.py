"""Race simulation and closed-circuit track for the AI racing harness - FROZEN (part of the GUI/simulator).

The viewer owns the race. Two racers (slots A and B) are driven by UDP driver
clients. Traffic cars are predetermined: their position is a pure function of
race time, s(t) = (s0 + speed * t) mod lap_length, on a fixed lateral offset.

Collisions between racers, traffic cars, and outer guardrails have real physical
consequences (no ghosting): impact impulse, speed loss, spin, and an animated
3D explosion on hard impacts.
"""
import math

LAPS_TO_WIN = 5
DT = 0.05                 # seconds per simulation step (20 Hz)
TRACK_WIDTH = 14.0        # metres
BARRIER_OFFSET = 3.2      # guardrails sit 3.2 m past the asphalt edge
CONTROL_TIMEOUT = 0.25    # if a driver sends nothing for this long (race time), coast

# Car physics (bounded by real limits)
MAX_ACCEL = 6.5           # m/s^2 at full throttle
MAX_BRAKE = 12.5          # m/s^2 at full brake
DRAG = 0.0009             # quadratic drag coefficient
ROLL_RESIST = 0.3         # m/s^2
TOP_SPEED = 45.0          # m/s hard cap (~162 km/h)
MAX_STEER_ANGLE = 0.45    # rad at |steer| = 1
WHEELBASE = 2.7           # m
MAX_LAT_ACCEL = 9.2       # m/s^2 grip limit (~0.94 g); beyond this the car slides wide
OFFTRACK_DECEL = 2.2      # m/s^2 extra slowing on grass
CAR_LENGTH = 4.5          # m
CAR_WIDTH = 1.9           # m
CAR_RADIUS = 1.95         # m effective collision radius
EXPLOSION_IMPACT_MPS = 0.0  # ANY real collision explodes and eliminates (no speed threshold)
EXPLOSION_DURATION = 2.2  # seconds
CRASH_HOLD_S = 2.4        # seconds car stays halted/charred before respawning
RESPAWN_GRACE_S = 1.5     # brief collision grace right after respawn


def wrap_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class Track:
    """Closed circuit given by a smooth polar curve, sampled by arc length."""

    def __init__(self, n=1440):
        self.width = TRACK_WIDTH
        raw = []
        m = 4000
        for i in range(m):
            t = 2 * math.pi * i / m
            r = 1.0 + 0.16 * math.sin(3 * t + 0.6) + 0.07 * math.cos(2 * t)
            raw.append((120.0 * r * math.cos(t), 80.0 * r * math.sin(t)))
        cum = [0.0]
        for i in range(m):
            x1, y1 = raw[i]
            x2, y2 = raw[(i + 1) % m]
            cum.append(cum[-1] + math.hypot(x2 - x1, y2 - y1))
        self.length = cum[-1]
        pts = []
        j = 0
        for k in range(n):
            s = self.length * k / n
            while cum[j + 1] < s:
                j += 1
            seg = cum[j + 1] - cum[j] or 1e-9
            u = (s - cum[j]) / seg
            x1, y1 = raw[j]
            x2, y2 = raw[(j + 1) % m]
            pts.append((x1 + (x2 - x1) * u, y1 + (y2 - y1) * u))
        self.pts = pts
        self.n = n
        self.ds = self.length / n
        self.headings = []
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            self.headings.append(math.atan2(y2 - y1, x2 - x1))
        self.curvature = []
        for i in range(n):
            dh = wrap_angle(self.headings[(i + 1) % n] - self.headings[(i - 1) % n])
            self.curvature.append(dh / (2 * self.ds))

    def index_at(self, s):
        return int((s % self.length) / self.ds) % self.n

    def frame_at(self, s):
        """Return (x, y, heading, left_nx, left_ny) on the centre line at arc length s."""
        s = s % self.length
        f = s / self.ds
        i = int(f) % self.n
        u = f - int(f)
        x1, y1 = self.pts[i]
        x2, y2 = self.pts[(i + 1) % self.n]
        x = x1 + (x2 - x1) * u
        y = y1 + (y2 - y1) * u
        h = self.headings[i]
        return x, y, h, -math.sin(h), math.cos(h)

    def pose(self, s, lateral):
        x, y, h, nx, ny = self.frame_at(s)
        return x + nx * lateral, y + ny * lateral, h

    def curvature_at(self, s):
        return self.curvature[self.index_at(s)]

    def locate(self, x, y, hint_idx=None):
        """Nearest centre-line point. Returns (index, s, lateral)."""
        if hint_idx is None:
            rng = range(self.n)
        else:
            rng = [(hint_idx + k) % self.n for k in range(-60, 61)]
        best_i, best_d = 0, 1e18
        for i in rng:
            px, py = self.pts[i]
            d = (px - x) ** 2 + (py - y) ** 2
            if d < best_d:
                best_d, best_i = d, i
        best = None
        for i in ((best_i - 1) % self.n, best_i):
            x1, y1 = self.pts[i]
            x2, y2 = self.pts[(i + 1) % self.n]
            vx, vy = x2 - x1, y2 - y1
            L2 = vx * vx + vy * vy or 1e-9
            u = max(0.0, min(1.0, ((x - x1) * vx + (y - y1) * vy) / L2))
            px, py = x1 + vx * u, y1 + vy * u
            d = (px - x) ** 2 + (py - y) ** 2
            if best is None or d < best[0]:
                seg = math.sqrt(L2)
                h = math.atan2(vy, vx)
                lat = -(x - px) * math.sin(h) + (y - py) * math.cos(h)
                best = (d, (i + u * seg / self.ds), (i * self.ds + u * seg) % self.length, lat)
        return int(best[1]) % self.n, best[2], best[3]


# Predetermined traffic: fixed start position, speed, and lane offset. Never changes.
TRAFFIC_PLAN = [
    {"id": "T1", "s0": 65.0,  "speed": 9.0,  "lateral": -3.5, "model": "130"},
    {"id": "T2", "s0": 175.0, "speed": 11.0, "lateral":  3.5, "model": "130"},
    {"id": "T3", "s0": 290.0, "speed": 8.0,  "lateral":  0.0, "model": "130"},
    {"id": "T4", "s0": 405.0, "speed": 10.0, "lateral": -3.5, "model": "130"},
    {"id": "T5", "s0": 525.0, "speed": 9.5,  "lateral":  3.5, "model": "130"},
]


def _obb_overlap(ax, ay, ah, bx, by, bh, half_l=CAR_LENGTH * 0.50, half_w=CAR_WIDTH * 0.50):
    """Exact 2D SAT oriented-bounding-box overlap test between two cars.
    Returns (colliding, nx, ny, depth) where (nx, ny) points from A to B.
    """
    dx, dy = bx - ax, by - ay
    if dx * dx + dy * dy > (CAR_LENGTH * 1.15) ** 2:
        return False, 0.0, 0.0, 0.0
    ca, sa = math.cos(ah), math.sin(ah)
    cb, sb = math.cos(bh), math.sin(bh)
    axes = ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb))
    min_overlap = 1e9
    best_nx, best_ny = 1.0, 0.0
    for ux, uy in axes:
        proj_a = abs(ca * ux + sa * uy) * half_l + abs(-sa * ux + ca * uy) * half_w
        proj_b = abs(cb * ux + sb * uy) * half_l + abs(-sb * ux + cb * uy) * half_w
        dist = dx * ux + dy * uy
        overlap = (proj_a + proj_b) - abs(dist)
        if overlap <= 0.0:
            return False, 0.0, 0.0, 0.0
        if overlap < min_overlap:
            min_overlap = overlap
            sign = 1.0 if dist >= 0.0 else -1.0
            best_nx, best_ny = ux * sign, uy * sign
    return True, best_nx, best_ny, min_overlap


class Racer:
    def __init__(self, slot, s, lateral):
        self.slot = slot
        self.start_s = s
        self.s = s
        self.lateral = lateral
        self.idx = None
        self.speed = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self.steer = 0.0
        self.laps = 0
        self.lap_times = []
        self.finished = False
        self.finish_time = None
        self.finish_order = None
        self.offtrack = False
        self.sliding = False
        self.contacts = 0
        self.crashes = 0
        self.crashed = False
        self.exploded = False
        self.crash_timer = 0.0
        self.crash_reason = ""
        self.grace_timer = 0.0
        self.alive = True
        self.eliminated = False
        self.eliminated_reason = ""
        self.eliminated_detail = ""
        self.eliminated_at_s = None
        self.eliminated_speed_kmh = 0.0
        self.eliminated_lap = 0
        self.last_action_time = None
        self.actions_received = 0
        self.x = self.y = self.heading = 0.0
        self.wheel_spin = 0.0
        self.yaw_rate = 0.0          # rad/s, positive = turning left
        self.accel_long = 0.0        # m/s^2
        self.accel_lat = 0.0         # m/s^2, positive = left
        self.jerk_long = 0.0         # m/s^3
        self.jerk_lat = 0.0
        self.lat_oscillation = 0.0   # |change| of lateral accel, m/s^2
        self.long_oscillation = 0.0
        self.wheel_grip_min = 1.0    # 1 = full grip, 0 = fully sliding
        self.wheel_skid = 0.0        # 0 = no skid, 1 = sliding
        self.body_slip = 0.0


class Race:
    def __init__(self, laps=LAPS_TO_WIN, max_time=400.0):
        self.track = Track()
        self.laps_to_win = laps
        self.max_time = max_time
        self.time = 0.0
        self.tick = 0
        self.state = "waiting"      # waiting -> racing -> finished
        self.end_reason = None
        self.racers = {"A": Racer("A", 6.0, 3.0), "B": Racer("B", 6.0, -3.0)}
        for r in self.racers.values():
            r.idx = self.track.index_at(r.s)
            r.x, r.y, r.heading = self.track.pose(r.s, r.lateral)
        self.events = []
        self.explosions = []
        self._next_exp_id = 1
        self.both_dead_at = None

    # ---------- traffic ----------
    def traffic(self, t=None):
        t = self.time if t is None else t
        out = []
        for p in TRAFFIC_PLAN:
            s = (p["s0"] + p["speed"] * t) % self.track.length
            x, y, h = self.track.pose(s, p["lateral"])
            out.append({
                "id": p["id"], "s": s, "lateral": p["lateral"], "speed": p["speed"],
                "x": x, "y": y, "heading": h, "model": p.get("model", "130"),
            })
        return out

    # ---------- control ----------
    def set_action(self, slot, throttle, brake, steer):
        r = self.racers[slot]
        if r.eliminated:
            # Dead drivers are kicked out: ignore their inputs for the rest of this heat.
            r.throttle = r.brake = r.steer = 0.0
            r.last_action_time = self.time
            r.actions_received += 1
            return
        r.throttle = max(0.0, min(1.0, throttle))
        r.brake = max(0.0, min(1.0, brake))
        r.steer = max(-1.0, min(1.0, steer))
        r.last_action_time = self.time
        r.actions_received += 1

    def start(self):
        if self.state == "waiting":
            self.state = "racing"
            self.events.append({"t": 0.0, "event": "start"})

    # ---------- explosions & crashes ----------
    def trigger_explosion(self, x, y, who, reason, intensity=1.0):
        exp = {
            "id": self._next_exp_id,
            "x": round(x, 2),
            "y": round(y, 2),
            "z": 0.85,
            "t0": round(self.time, 3),
            "duration": EXPLOSION_DURATION,
            "who": who,
            "reason": reason,
            "intensity": round(intensity, 2),
        }
        self._next_exp_id += 1
        self.explosions.append(exp)
        self.events.append({
            "t": round(self.time, 2),
            "event": "explosion",
            "who": who,
            "reason": reason,
            "x": exp["x"],
            "y": exp["y"],
        })

    def _crash_racer(self, r, ix, iy, reason, impact_mps, detail=None):
        """Explode and permanently eliminate r for the rest of this heat (no respawn)."""
        if r.eliminated or r.crashed:
            return
        r.crashed = True
        r.exploded = True
        r.alive = False
        r.eliminated = True
        r.eliminated_reason = reason
        r.eliminated_at_s = round(self.time, 2)
        r.eliminated_speed_kmh = round(r.speed * 3.6, 1)
        r.eliminated_lap = min(self.laps_to_win, r.laps + 1)
        r.eliminated_detail = detail or ("Crashed (%s) at %.1f km/h on Lap %d" % (
            reason, r.eliminated_speed_kmh, r.eliminated_lap))
        r.crash_timer = CRASH_HOLD_S
        r.crash_reason = reason
        r.crashes += 1
        r.speed *= 0.15
        r.throttle = r.brake = r.steer = 0.0
        r.accel_long = -min(35.0, max(8.0, impact_mps * 4.0))
        r.wheel_grip_min = 0.0
        r.wheel_skid = 1.0
        self.trigger_explosion(ix, iy, r.slot, reason, intensity=min(1.6, 0.95 + impact_mps / 18.0))
        self.events.append({
            "t": round(self.time, 2), "event": "eliminated", "slot": r.slot,
            "reason": reason, "detail": r.eliminated_detail,
        })

    def _respawn_racer(self, r):
        r.crashed = False
        r.exploded = False
        r.crash_timer = 0.0
        r.crash_reason = ""
        r.grace_timer = RESPAWN_GRACE_S
        r.speed = 0.0
        r.accel_long = 0.0
        r.accel_lat = 0.0
        r.yaw_rate = 0.0
        r.wheel_grip_min = 1.0
        r.wheel_skid = 0.0
        r.lateral = 0.0
        r.x, r.y, r.heading = self.track.pose(r.s, 0.0)
        r.idx = self.track.index_at(r.s)

    # ---------- stepping ----------
    def step(self):
        if self.state != "racing":
            return
        dt = DT
        traffic = self.traffic(self.time + dt)
        for r in self.racers.values():
            if r.grace_timer > 0.0:
                r.grace_timer = max(0.0, r.grace_timer - dt)
            if r.eliminated or r.crashed:
                # Dead: the wreck stays stopped where it exploded for the rest of the heat.
                r.crash_timer = max(0.0, r.crash_timer - dt)
                r.speed = max(0.0, r.speed - 14.0 * dt)
                r.x += math.cos(r.heading) * r.speed * dt
                r.y += math.sin(r.heading) * r.speed * dt
                r.accel_long *= 0.7
                r.accel_lat *= 0.7
                r.throttle = r.brake = r.steer = 0.0
            else:
                self._drive(r, dt)
        self._collisions(traffic)
        for r in self.racers.values():
            self._locate_and_count(r)
            self._barrier_check(r)
        # prune expired explosions
        self.explosions = [e for e in self.explosions if self.time - e["t0"] <= e["duration"]]
        self.time += dt
        self.tick += 1
        self._check_end()

    def _drive(self, r, dt):
        if r.last_action_time is None or self.time - r.last_action_time > CONTROL_TIMEOUT:
            throttle, brake, steer = 0.0, 0.0, r.steer * 0.9
        else:
            throttle, brake, steer = r.throttle, r.brake, r.steer
        if r.finished:
            throttle, brake = 0.3, 0.0
        v = r.speed
        accel = throttle * MAX_ACCEL - brake * MAX_BRAKE - DRAG * v * v - (ROLL_RESIST if v > 0.1 else 0.0)
        half = self.track.width / 2.0
        r.offtrack = abs(r.lateral) > half
        if r.offtrack:
            accel -= OFFTRACK_DECEL
        v = max(0.0, min(TOP_SPEED, v + accel * dt))
        yaw = v / WHEELBASE * math.tan(steer * MAX_STEER_ANGLE)
        r.sliding = False
        if v > 1.0 and abs(yaw) * v > MAX_LAT_ACCEL:
            yaw = math.copysign(MAX_LAT_ACCEL / v, yaw)
            r.sliding = True
        prev_speed = r.speed
        r.heading = wrap_angle(r.heading - yaw * dt)   # positive steer = right
        r.x += math.cos(r.heading) * v * dt
        r.y += math.sin(r.heading) * v * dt
        r.speed = v
        r.wheel_spin = (r.wheel_spin + v * dt / 0.32) % (2.0 * math.pi)
        r.yaw_rate = -yaw
        accel_long = (v - prev_speed) / dt
        accel_lat = v * r.yaw_rate
        r.jerk_long = (accel_long - r.accel_long) / dt
        r.jerk_lat = (accel_lat - r.accel_lat) / dt
        r.long_oscillation = abs(accel_long - r.accel_long)
        r.lat_oscillation = abs(accel_lat - r.accel_lat)
        r.accel_long = accel_long
        r.accel_lat = accel_lat
        demand = abs(accel_lat) / MAX_LAT_ACCEL
        r.wheel_grip_min = max(0.0, min(1.0, 1.0 - max(0.0, demand - 0.85) / 0.15)) if demand > 0.85 else 1.0
        if r.sliding:
            r.wheel_grip_min = min(r.wheel_grip_min, 0.35)
        if r.offtrack:
            r.wheel_grip_min = min(r.wheel_grip_min, 0.6)
        r.wheel_skid = 1.0 if r.sliding else max(0.0, 1.0 - r.wheel_grip_min)
        r.body_slip = 0.0

    def _barrier_check(self, r):
        if r.eliminated or r.crashed:
            return
        wall = self.track.width / 2.0 + BARRIER_OFFSET
        if abs(r.lateral) >= wall:
            sign = 1.0 if r.lateral > 0 else -1.0
            # push back inside guardrail
            r.lateral = sign * (wall - 0.35)
            x, y, th, nx, ny = self.track.frame_at(r.s)
            r.x = x + nx * r.lateral
            r.y = y + ny * r.lateral
            impact = r.speed
            r.contacts += 1
            self.events.append({"t": round(self.time, 2), "event": "contact", "who": "%s-guardrail" % r.slot,
                                "impact_mps": round(impact, 2)})
            # ANY guardrail hit is fatal.
            self._crash_racer(r, r.x, r.y, "hit guardrail", impact,
                              detail="Crashed into the guardrail at %.1f km/h on Lap %d" % (
                                  impact * 3.6, min(self.laps_to_win, r.laps + 1)))

    def _collisions(self, traffic):
        # Racer vs Racer (a live car that hits the other car OR its wreck is eliminated too)
        ra, rb = self.racers["A"], self.racers["B"]
        if not (ra.eliminated and rb.eliminated):
            hit, nx, ny, depth = _obb_overlap(ra.x, ra.y, ra.heading, rb.x, rb.y, rb.heading)
            if hit:
                push = depth * 0.5 + 0.08
                if not ra.eliminated:
                    ra.x -= nx * push * (2.0 if rb.eliminated else 1.0)
                    ra.y -= ny * push * (2.0 if rb.eliminated else 1.0)
                if not rb.eliminated:
                    rb.x += nx * push * (2.0 if ra.eliminated else 1.0)
                    rb.y += ny * push * (2.0 if ra.eliminated else 1.0)
                vax, vay = ra.speed * math.cos(ra.heading), ra.speed * math.sin(ra.heading)
                vbx, vby = rb.speed * math.cos(rb.heading), rb.speed * math.sin(rb.heading)
                closing = (vax - vbx) * nx + (vay - vby) * ny
                impact = max(abs(closing), abs(ra.speed - rb.speed) * 0.5)
                ix, iy = 0.5 * (ra.x + rb.x), 0.5 * (ra.y + rb.y)
                was_dead = {"A": ra.eliminated, "B": rb.eliminated}
                for me, other in ((ra, rb), (rb, ra)):
                    if me.eliminated:
                        continue
                    me.contacts += 1
                    self.events.append({"t": round(self.time, 2), "event": "contact",
                                        "who": "%s-%s" % (me.slot, other.slot), "impact_mps": round(impact, 2)})
                    wreck = " (wreck)" if was_dead[other.slot] else ""
                    self._crash_racer(me, ix, iy, "hit Car %s" % other.slot, impact,
                                      detail="Crashed into Car %s%s at %.1f km/h on Lap %d" % (
                                          other.slot, wreck, me.speed * 3.6, min(self.laps_to_win, me.laps + 1)))

        # Racer vs Yellow Traffic: ANY touch is fatal (traffic never deflects).
        for r in self.racers.values():
            if r.eliminated or r.crashed:
                continue
            for c in traffic:
                hit, nx, ny, depth = _obb_overlap(r.x, r.y, r.heading, c["x"], c["y"], c["heading"])
                if not hit:
                    continue
                push = depth + 0.15
                r.x -= nx * push
                r.y -= ny * push
                vrx, vry = r.speed * math.cos(r.heading), r.speed * math.sin(r.heading)
                vtx, vty = c["speed"] * math.cos(c["heading"]), c["speed"] * math.sin(c["heading"])
                closing = (vrx - vtx) * nx + (vry - vty) * ny
                impact = max(closing, abs(r.speed - c["speed"]), 0.0)
                r.contacts += 1
                self.events.append({
                    "t": round(self.time, 2),
                    "event": "contact",
                    "who": "%s-%s" % (r.slot, c["id"]),
                    "impact_mps": round(impact, 2),
                })
                ix, iy = 0.5 * (r.x + c["x"]), 0.5 * (r.y + c["y"])
                self._crash_racer(r, ix, iy, "hit traffic %s" % c["id"], impact,
                                  detail="Crashed into yellow traffic %s at %.1f km/h on Lap %d" % (
                                      c["id"], r.speed * 3.6, min(self.laps_to_win, r.laps + 1)))
                break

    def _locate_and_count(self, r):
        idx, s, lat = self.track.locate(r.x, r.y, r.idx)
        prev_s = r.s
        r.idx, r.s, r.lateral = idx, s, lat
        L = self.track.length
        delta = s - prev_s
        if delta < -L / 2:
            if not r.finished:
                r.laps += 1
                r.lap_times.append(round(self.time + DT, 2))
                self.events.append({"t": round(self.time + DT, 2), "event": "lap", "slot": r.slot, "lap": r.laps})
                if r.laps >= self.laps_to_win:
                    r.finished = True
                    r.finish_time = round(self.time + DT, 2)
                    r.finish_order = 1 + sum(1 for o in self.racers.values() if o.finished and o is not r)
                    self.events.append({"t": r.finish_time, "event": "finish", "slot": r.slot})
        elif delta > L / 2:
            if r.laps > 0 and not r.finished:
                r.laps -= 1

    def _check_end(self):
        rs = list(self.racers.values())
        alive = [r for r in rs if not r.eliminated]
        if any(r.finished for r in rs):
            self.state = "finished"
            winner = [r.slot for r in rs if r.finish_order == 1][0]
            self.end_reason = "racer %s completed %d laps" % (winner, self.laps_to_win)
        elif not alive:
            # Both dead: let the explosions play out, then end the heat.
            if self.both_dead_at is None:
                self.both_dead_at = self.time
            elif self.time - self.both_dead_at >= EXPLOSION_DURATION + 0.6:
                self.state = "finished"
                self.end_reason = "both racers died - no survivors"
        elif len(alive) == 1 and self.time >= self.max_time:
            self.state = "finished"
            self.end_reason = "racer %s wins - opponent died" % alive[0].slot
        elif self.time >= self.max_time:
            self.state = "finished"
            self.end_reason = "timeout after %.1f s" % self.max_time

    # ---------- observations ----------
    def physics_constants(self):
        return {
            "dt": DT,
            "tick_hz": int(round(1.0 / DT)),
            "track_length_m": round(self.track.length, 3),
            "laps_total": self.laps_to_win,
            "track_width_m": self.track.width,
            "half_width_m": self.track.width / 2.0,
            "barrier_offset_m": BARRIER_OFFSET,
            "max_speed_mps": TOP_SPEED,
            "max_accel_mps2": MAX_ACCEL,
            "max_brake_mps2": MAX_BRAKE,
            "max_steer_angle_rad": MAX_STEER_ANGLE,
            "wheelbase_m": WHEELBASE,
            "tire_grip_lat_accel_mps2": MAX_LAT_ACCEL,
            "slip_threshold_lat_accel_mps2": MAX_LAT_ACCEL,
            "drag_coeff": DRAG,
            "roll_resist_mps2": ROLL_RESIST,
            "offtrack_decel_mps2": OFFTRACK_DECEL,
            "car_length_m": CAR_LENGTH,
            "car_width_m": CAR_WIDTH,
            "car_radius_m": CAR_RADIUS,
            "explosion_impact_mps": EXPLOSION_IMPACT_MPS,
            "g": 9.81,
        }

    def observation(self, slot):
        r = self.racers[slot]
        tr = self.track
        _, _, th, _, _ = tr.frame_at(r.s)
        look_d = [10, 20, 30, 45, 60, 80]
        kap_d = [0, 8, 16, 26, 38, 52, 70, 92]
        hdg_d = [12, 24, 40, 60, 85, 110]
        curv = [round(tr.curvature_at(r.s + d), 5) for d in look_d]
        herr = []
        for d in look_d:
            _, _, h2, _, _ = tr.frame_at(r.s + d)
            herr.append(round(wrap_angle(h2 - r.heading), 4))
        kap = [round(tr.curvature_at(r.s + d), 5) for d in kap_d]
        hdg_look = []
        for d in hdg_d:
            _, _, h2, _, _ = tr.frame_at(r.s + d)
            hdg_look.append(round(wrap_angle(h2 - th), 4))
        half = tr.width / 2.0
        ch, sh = math.cos(r.heading), math.sin(r.heading)
        neigh = []
        others = []
        for o in self.racers.values():
            if o is not r:
                others.append(("opponent", o.slot, o.x, o.y, o.speed, o.heading, o.s, o.lateral))
        for c in self.traffic():
            others.append(("traffic", c["id"], c["x"], c["y"], c["speed"], c["heading"], c["s"], c["lateral"]))
        L = tr.length
        for kind, oid, x, y, sp, h, os_, olat in others:
            dx, dy = x - r.x, y - r.y
            fwd = dx * ch + dy * sh
            left = -dx * sh + dy * ch
            ds = (os_ - r.s + L / 2.0) % L - L / 2.0
            neigh.append({
                "kind": kind,
                "id": oid,
                "ds": round(ds, 2),
                "dlat": round(olat - r.lateral, 2),
                "dv": round(sp - r.speed, 2),
                "speed": round(sp, 2),
                "speed_mps": round(sp, 2),
                "forward_m": round(fwd, 2),
                "left_m": round(left, 2),
                "distance_m": round(math.hypot(dx, dy), 2),
                "lateral_m": round(olat, 2),
            })
        neigh.sort(key=lambda n: n["distance_m"])
        heading_err = wrap_angle(r.heading - th)
        lon_g = r.accel_long / 9.81
        lat_g = r.accel_lat / 9.81
        tot_g = math.hypot(lon_g, lat_g)
        physics = {
            "speed_ms": round(r.speed, 3),
            "speed_kmh": round(r.speed * 3.6, 2),
            "vx": round(r.speed, 3),
            "vy": 0.0,
            "vx_world": round(r.speed * ch, 3),
            "vy_world": round(r.speed * sh, 3),
            "accel_long_g": round(lon_g, 4),
            "accel_lat_g": round(lat_g, 4),
            "total_g": round(tot_g, 4),
            "accel_long_mps2": round(r.accel_long, 3),
            "accel_lat_mps2": round(r.accel_lat, 3),
            "heading_rad": round(r.heading, 4),
            "heading_err_rad": round(heading_err, 4),
            "track_heading_rad": round(th, 4),
            "yaw_rate_rad_s": round(r.yaw_rate, 4),
            "body_slip_angle_rad": round(r.body_slip, 4),
            "wheel_grip_min": round(r.wheel_grip_min, 3),
            "wheel_skid": round(r.wheel_skid, 3),
            "jerk_long_mps3": round(r.jerk_long, 3),
            "jerk_lat_mps3": round(r.jerk_lat, 3),
            "long_oscillation_mps2": round(r.long_oscillation, 3),
            "lat_oscillation_mps2": round(r.lat_oscillation, 3),
            "throttle": round(r.throttle, 3),
            "brake": round(r.brake, 3),
            "steer": round(r.steer, 3),
            "s": round(r.s, 2),
            "lat": round(r.lateral, 3),
            "half_w": round(half, 3),
            "left_edge_clearance_m": round(half - r.lateral, 3),
            "right_edge_clearance_m": round(half + r.lateral, 3),
            "offtrack": r.offtrack,
            "sliding": r.sliding,
            "crashed": r.crashed,
            "exploded": r.exploded,
            "crash_reason": r.crash_reason,
            "crashes": r.crashes,
            "alive": not r.eliminated,
            "eliminated": r.eliminated,
            "eliminated_reason": r.eliminated_reason,
            "eliminated_detail": r.eliminated_detail,
            "eliminated_at_s": r.eliminated_at_s,
            "lap": r.laps,
            "laps_total": self.laps_to_win,
            "lap_progress": round((r.s % L) / L, 4),
            "distance_to_finish_m": round((L - r.s) % L, 2),
            "lookahead_distances_m": look_d,
            "lookahead_curvature": curv,
            "lookahead_heading_error": herr,
            "curvature_lookahead_distances_m": kap_d,
            "curvature_lookahead": kap,
            "heading_lookahead_distances_m": hdg_d,
            "heading_lookahead": hdg_look,
            "nearby_cars": neigh,
            "x": round(r.x, 2),
            "y": round(r.y, 2),
        }
        return {
            "tick": self.tick,
            "slot": slot,
            "race_state": self.state,
            "time_s": round(self.time, 2),
            "lap": r.laps,
            "laps_total": self.laps_to_win,
            "finished": r.finished,
            "crashed": r.crashed,
            "exploded": r.exploded,
            "crash_reason": r.crash_reason,
            "crashes": r.crashes,
            "alive": not r.eliminated,
            "eliminated": r.eliminated,
            "eliminated_reason": r.eliminated_reason,
            "eliminated_detail": r.eliminated_detail,
            "eliminated_at_s": r.eliminated_at_s,
            "speed_mps": round(r.speed, 3),
            "speed_kmh": round(r.speed * 3.6, 2),
            "x": round(r.x, 2),
            "y": round(r.y, 2),
            "heading": round(r.heading, 4),
            "track_heading": round(th, 4),
            "heading_error": round(heading_err, 4),
            "lateral_m": round(r.lateral, 3),
            "offtrack": r.offtrack,
            "s_m": round(r.s, 2),
            "lap_length_m": round(L, 2),
            "distance_to_finish_m": round((L - r.s) % L, 2),
            "track_width_m": tr.width,
            "lookahead_distances_m": look_d,
            "lookahead_curvature": curv,
            "lookahead_heading_error": herr,
            "neighbors": neigh,
            "throttle": round(r.throttle, 3),
            "brake": round(r.brake, 3),
            "steer": round(r.steer, 3),
            "physics": physics,
        }

    def snapshot(self):
        return {
            "state": self.state,
            "time": round(self.time, 2),
            "tick": self.tick,
            "end_reason": self.end_reason,
            "explosions": list(self.explosions),
            "racers": {
                k: {
                    "x": r.x, "y": r.y, "heading": r.heading, "speed": r.speed, "laps": r.laps,
                    "lateral": r.lateral, "throttle": r.throttle, "brake": r.brake, "steer": r.steer,
                    "finished": r.finished, "offtrack": r.offtrack, "contacts": r.contacts,
                    "crashes": r.crashes, "crashed": r.crashed, "exploded": r.exploded,
                    "alive": not r.eliminated, "eliminated": r.eliminated,
                    "eliminated_reason": r.eliminated_reason, "eliminated_detail": r.eliminated_detail,
                    "eliminated_at_s": r.eliminated_at_s,
                    "crash_reason": r.crash_reason, "crash_timer": r.crash_timer,
                    "accel_long": r.accel_long, "accel_lat": r.accel_lat,
                    "wheel_grip_min": r.wheel_grip_min, "wheel_skid": r.wheel_skid,
                    "wheel_spin": r.wheel_spin, "lap_times": r.lap_times, "s": r.s,
                }
                for k, r in self.racers.items()
            },
            "traffic": self.traffic(),
        }

