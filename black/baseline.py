"""Phase 2 baseline driver (kept as the safety net if the main driver cannot start): follows the centerline with a conservative speed profile and never gives up.

Phase 2 safety net. Grip is assumed at the bottom of each hidden range, corners at 80% of it.
Recovery covers: stuck (incl. against a wall), wrong way, on grass, a missed checkpoint and
no checkpoint progress (the engine disqualifies after STALL_TICKS without one).
"""

import math
import sys
import time

import physics as P
from trackmodel import TrackModel

MU_LOW = (0.95, 0.55, 0.35)  # bottom of the hidden ranges: asphalt, gravel, grass
DEBUG_REC = False
REC_MU = (1.05, 0.65, 0.42)  # mid-range guess for recovery manoeuvres


def build_profile(tm, mu_of_point, k, tyre, corner_safety, brake_safety, vcap):
    """Centerline target speed: corner limits, then a conservative backward braking pass."""
    from speedprofile import corner_speed
    n = tm.n
    g = k.G
    kap = tm.curv
    v = [0.0] * n
    for i in range(n):
        mg = mu_of_point(i) * tyre * g
        kk = max(abs(kap[(i - 1) % n]), abs(kap[i]), abs(kap[(i + 1) % n]))
        v[i] = corner_speed(mg, kk, k, corner_safety, vcap)
    seg_len = tm.t.seg_len
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            vj = v[j]
            mg = min(mu_of_point(i), mu_of_point(j)) * tyre * g * max(k.GRIP_FLOOR, 1 + k.DOWNFORCE * vj * vj)
            lat = vj * vj * abs(kap[i])
            avail = brake_safety * mg
            a = math.sqrt(max(avail * avail - lat * lat, 0.0)) if lat < avail else 0.15 * avail
            a = min(a, k.BRAKE_ACCEL * 0.95)
            vb = math.sqrt(vj * vj + 2 * a * seg_len[i])
            if vb < v[i]:
                v[i] = vb
    return v


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class BaselineDriver:
    CORNER_SAFETY = 0.80
    BRAKE_SAFETY = 0.70

    def __init__(self, init):
        self.me = init.get("you", 0)
        self.k = P.Consts(init.get("constants"))
        P.set_global_constants(self.k)
        self.track = P.Track(init["track"], self.k.KERB_WIDTH)
        self.tm = TrackModel(self.track)
        self.laps = init.get("laps", 2)
        self.max_ticks = init.get("maxTicks", 10 ** 9)
        self.stall_ticks = int(getattr(self.k, "STALL_TICKS", 600))
        self.vcap = min(90.0, self.k.REV_LIMIT_SPEED + 5)
        self.tyre_built = None
        self.profile = None
        self._rebuild(0.0)

        # Progress / recovery state.
        self.last_cp = None
        self.last_cp_tick = 0
        self.stuck_ticks = 0
        self.reverse_left = 0
        self.rec_cmd = (0.3, 0.0)
        self.rec_left = 0
        self.rec_cooldown = 0
        self.last_steer = 0.0

    # ------------------------------------------------------------------ profile
    def _mu_point(self, i):
        return MU_LOW[self.track.surfaces[i]]

    def _rebuild(self, distance):
        tg = P.tyre_grip(self.k, distance)
        self.profile = build_profile(self.tm, self._mu_point, self.k, tg, self.CORNER_SAFETY,
                                     self.BRAKE_SAFETY, self.vcap)
        self.tyre_built = tg

    def target_speed(self, s):
        i, f = self.tm.seg_at(s)
        j = (i + 1) % self.tm.n
        return self.profile[i] + (self.profile[j] - self.profile[i]) * f

    # ------------------------------------------------------------------ main
    def drive(self, msg):
        """Returns (throttle, steer, boost, drawing or None)."""
        me = None
        for c in msg.get("cars", ()):
            if c.get("id") == self.me:
                me = c
                break
        if me is None:
            return 0.0, 0.0, 0, None
        tick = msg.get("tick", 0)
        k = self.k
        x, y, h = me["x"], me["y"], me["heading"]
        vx, vy = me["vx"], me["vy"]
        speed = math.hypot(vx, vy)
        v_long = vx * math.cos(h) + vy * math.sin(h)
        dist = me.get("distance", 0.0)
        surface = me.get("surface", 0)

        # Rain (RULES.md section 8) as a grip factor, with the worst asphalt loss.
        try:
            rain = min(1.0, max(0.0, float(msg.get("rain", 0.0))))
        except (TypeError, ValueError):
            rain = 0.0
        tg = P.tyre_grip(k, dist) * (1 - 0.4 * (rain if rain == rain else 0.0))
        if abs(tg - self.tyre_built) > 0.004:
            self._rebuild(dist)

        # Where are we on the track?
        p = self.track.project(x, y)
        s = self.tm.s_of(p.seg, p.t)

        # Checkpoint progress.
        ncp = me.get("nextCheckpoint", 0)
        if ncp != self.last_cp:
            self.last_cp = ncp
            self.last_cp_tick = tick
        no_progress = tick - self.last_cp_tick
        cp_list = self.tm.cp_index
        cp_i = cp_list[ncp % len(cp_list)] if cp_list else 0
        cp_s = self.tm.arc[cp_i]
        to_cp = self.tm.ahead(s, cp_s)  # metres to go to the next checkpoint
        # Passed the checkpoint without it counting (e.g. went round it backwards): go back.
        missed_cp = to_cp > self.tm.length - 150 and self.tm.length - to_cp > 8

        # ---- steering: pure pursuit on the centerline ----
        look = clamp(6.0 + 0.45 * speed, 8.0, 32.0)
        if missed_cp:
            tx, ty = self.tm.point_at(cp_s - 15.0)  # behind the checkpoint, then drive through it
        else:
            tx, ty = self.tm.point_at(s + look)
        dx, dy = tx - x, ty - y
        ld = max(math.hypot(dx, dy), 1.0)
        alpha = wrap(math.atan2(dy, dx) - h)
        kappa = 2 * math.sin(alpha) / ld
        turn_scale = min(1.0, abs(v_long) / k.YAW_FULL_SPEED)
        want_yaw = kappa * max(abs(v_long), 2.0)
        steer = want_yaw / (k.YAW_MAX * max(turn_scale, 0.15))
        if abs(alpha) > 1.2:
            steer = math.copysign(1.0, alpha)
        steer = clamp(steer, -1.0, 1.0)

        # ---- speed target ----
        tyre_scale = 1.0
        vt = min(self.target_speed(s), self.target_speed(s + max(speed, 5.0) * k.DT * 2)) * tyre_scale
        if surface == P.SURFACE_GRASS:
            vt = min(vt, 14.0)
        if abs(alpha) > 0.6:
            vt = min(vt, 7.0)
        if missed_cp:
            vt = min(vt, 7.0)
        if no_progress > self.stall_ticks // 3:  # 10 s without a checkpoint: crawl to it
            vt = min(vt, 9.0)
        # Too close to the wall: slow down so the pursuit can bring us back.
        wall_room = self.track.wall_distance(p) - p.dist
        if wall_room < 2.5:
            vt = min(vt, 9.0)

        # ---- other cars: follow, never ram (overtaking comes later) ----
        follow = self._follow_limit(msg, me, x, y, h, speed)
        if follow < vt:
            vt = follow

        # ---- throttle within the friction circle ----
        mu_here = MU_LOW[2] if surface == P.SURFACE_GRASS else (
            MU_LOW[0] * k.KERB_GRIP if surface == P.SURFACE_KERB else MU_LOW[min(surface, 2)])
        grip = mu_here * tg * k.G * max(k.GRIP_FLOOR, 1 + k.DOWNFORCE * v_long * v_long)
        a_lat = abs(want_yaw * v_long)
        a_room = math.sqrt(max((0.9 * grip) ** 2 - a_lat * a_lat, (0.2 * grip) ** 2))
        err = vt - speed
        boost = 0
        if err > 0:
            v = max(abs(v_long), 1.0)
            engine = min(k.ENGINE_ACCEL, k.ENGINE_POWER / v) * (1 - k.DAMAGE_POWER_LOSS * me.get("damage", 0.0))
            throttle = min(1.0, a_room / engine if engine > 0 else 1.0)
            if err < 1.0:
                throttle = min(throttle, 0.3 + 0.7 * err)
            # Boost only on open road at speed, inside the grip.
            ahead_ok = self.target_speed(s + 60) > speed + 4 and self.target_speed(s + 120) > speed + 4
            if throttle >= 0.99 and speed > 22 and ahead_ok and surface in (0, 1) and abs(alpha) < 0.2:
                boost = 1
        else:
            need = min(-err / k.DT, k.BRAKE_ACCEL)
            throttle = -clamp(min(need, a_room * 0.95) / k.BRAKE_ACCEL, 0.0, 1.0)

        # ---- recovery: off the track, turned away, stuck or pinned against a wall ----
        # A planned manoeuvre (fixed command) is driven to its end; then the normal controller
        # takes over again. Re-planning happens at most every REPLAN ticks while in trouble.
        direction = -1.0 if missed_cp else 1.0
        track_dir = math.atan2(self.tm.ty[p.seg], self.tm.tx[p.seg]) + (math.pi if missed_cp else 0.0)
        head_err = wrap(h - track_dir)
        if speed < 1.0 and throttle > 0:
            self.stuck_ticks += 1
        else:
            self.stuck_ticks = 0
        trouble = (surface == P.SURFACE_GRASS or self.stuck_ticks > 10
                   or (abs(head_err) > 0.7 and speed < 15) or (wall_room < 1.5 and speed < 6))
        self.rec_cooldown -= 1
        if self.rec_left <= 0 and trouble and self.rec_cooldown <= 0:
            plan = self._plan_recovery(me, surface, s, direction)
            self.rec_cooldown = self.REPLAN
            if plan is not None:
                self.rec_cmd, self.rec_left = plan
        if self.rec_left > 0:
            self.rec_left -= 1
            throttle, steer = self.rec_cmd
            boost = 0

        self.last_steer = steer
        draw = None
        if tick % 4 == 0:
            draw = (f"@ line {x:.1f} {y:.1f} {tx:.1f} {ty:.1f}; dot {tx:.1f} {ty:.1f}; "
                    f"say {speed * 3.6:.0f}/{vt * 3.6:.0f}{' REC' if self.rec_left > 0 else ''}"
                    f"{' CP!' if missed_cp else ''}")
        return throttle, steer, boost, draw

    # ------------------------------------------------------------------ traffic
    def _follow_limit(self, msg, me, x, y, h, speed):
        """Highest speed that still lets us stop (relative to it) behind any car in our lane.
        Only active cars count: finished and DNF cars are off the track."""
        k = self.k
        c, sn = math.cos(h), math.sin(h)
        limit = 1e9
        brake = 0.55 * MU_LOW[0] * k.G
        width = 2 * k.CAR_RADIUS + 1.2
        for o in msg.get("cars", ()):
            if o.get("id") == self.me or o.get("finished") or o.get("dnf"):
                continue
            dx, dy = o["x"] - x, o["y"] - y
            ahead = dx * c + dy * sn
            if ahead <= 0 or ahead > 60:
                continue
            side = -dx * sn + dy * c
            # Their velocity along our heading; the lane widens a bit when they drift sideways.
            v_o = o["vx"] * c + o["vy"] * sn
            v_side = -o["vx"] * sn + o["vy"] * c
            if abs(side) > width + min(abs(v_side) * 0.5, 2.0):
                continue
            gap = ahead - 2 * k.CAR_RADIUS - 2.5
            v_o = max(v_o, 0.0)
            v_ok = math.sqrt(v_o * v_o + 2 * brake * gap) if gap > 0 else max(v_o - 2.0, 0.0)
            if v_ok < limit:
                limit = v_ok
        return limit

    # ------------------------------------------------------------------ recovery
    # Manoeuvres: (throttle, steer, ticks). (None, None, 0) = just the normal controller.
    REC_PLANS = [(None, None, 0)] + [(t, st, n) for n in (8, 20) for t in (1.0, -1.0) for st in (-1.0, 0.0, 1.0)]
    REC_HORIZON = 50
    REPLAN = 10

    def _sim_controller(self, car, p, direction):
        """Simplified copy of the normal controller, for rollouts: pursue the centerline."""
        k = self.k
        tm = self.tm
        h = car.heading
        c, sn = math.cos(h), math.sin(h)
        v_long = car.vx * c + car.vy * sn
        v = abs(v_long)
        s = tm.s_of(p.seg, p.t)
        look = 8.0 + 0.3 * v
        tx, ty = tm.point_at(s + direction * look)
        dx, dy = tx - car.x, ty - car.y
        ld = max(math.hypot(dx, dy), 1.0)
        alpha = wrap(math.atan2(dy, dx) - h)
        if abs(alpha) > 1.2:
            steer = 1.0 if alpha > 0 else -1.0
        else:
            ts = max(min(1.0, v / k.YAW_FULL_SPEED), 0.15)
            steer = clamp(2 * math.sin(alpha) / ld * max(v, 2.0) / (k.YAW_MAX * ts), -1.0, 1.0)
        vt = 6.0 if abs(alpha) > 0.6 else 12.0
        return (1.0 if v_long < vt else -0.5), steer

    def _plan_recovery(self, me, surface, s0, direction):
        """Rolls out each manoeuvre (then the normal controller) for REC_HORIZON ticks with the
        exact physics, grip guessed mid-range. Picks the most progress along the track, with a
        bonus for ending on the track and pointing the right way, and a heavy damage penalty."""
        k = self.k
        start = time.perf_counter()
        est = getattr(self, "est", None)
        mu = est.mus() if est is not None else REC_MU
        base = P.Car(k, me["x"], me["y"], me["heading"], me["vx"], me["vy"], me.get("energy", 0.0),
                     me.get("damage", 0.0), me.get("distance", 0.0))
        p0 = self.track.project(base.x, base.y)
        best = None
        best_j = -1e18
        tm = self.tm
        half_len = tm.length / 2
        for thr, st, n in self.REC_PLANS:
            car = base.copy()
            surf = surface
            p = p0
            for i in range(self.REC_HORIZON):
                if i < n:
                    a, b = thr, st
                else:
                    a, b = self._sim_controller(car, p, direction)
                surf, _, p = P.step_solo(car, a, b, 0.0, self.track, mu, surf, p.seg)
            s_end = tm.s_of(p.seg, p.t)
            prog = ((s_end - s0 + half_len) % tm.length - half_len) * direction
            tdir = math.atan2(tm.ty[p.seg], tm.tx[p.seg]) + (math.pi if direction < 0 else 0.0)
            err = wrap(car.heading - tdir)
            on_track = p.dist <= p.width / 2
            # Being back on the asphalt is worth far more than metres crawled on the grass.
            off = p.dist - p.width / 2
            j = (prog + 25.0 * on_track + 6.0 * math.cos(err) - 4.0 * (off if off > 0 else 0.0)
                 - 400.0 * (car.damage - base.damage))
            if DEBUG_REC:
                log(f"   plan {thr},{st},{n}: prog {prog:.1f} on {on_track} err {err:.2f} off {off:.1f} dmg {car.damage - base.damage:.3f} j {j:.1f}")
            if j > best_j:
                best_j = j
                best = ((thr, st), n) if n > 0 else None
            if time.perf_counter() > min(start + 0.006, getattr(self, "deadline", start + 0.006)):  # time guard
                break
        return best


def log(*a):
    print(*a, file=sys.stderr)
