"""Main driver (Phase 3): racing line + exact speed envelope + exact-model controller,
hidden-grip estimation with a tiny probe, recovery and car-following from the baseline.
"""

import math
import random
import sys
import time

import physics as P
from baseline import BaselineDriver, wrap
from controller import Controller
from estimator import GripEstimator
from raceline import RaceLine
from boostplan import BoostPlan
from lapmodel import LapModel
from speedprofile import envelope, envelope_steps

LINE_MU = (1.05, 0.65)  # grip assumed while shaping the line (mid-range; shape barely depends on it)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Driver(BaselineDriver):
    CS = 0.975  # share of the grip used in corners
    BS = 0.95  # share of the remaining grip used for braking
    INIT_BUDGET = 1.0  # seconds of init work (line), measured from Driver() start
    LINE_MARGIN = 1.0
    KERB_MARGIN = 1.2

    def __init__(self, init):
        t0 = time.perf_counter()
        super().__init__(init)
        k = self.k
        self.ctrl = Controller(k)
        setup = init.get("setup") if isinstance(init.get("setup"), dict) else {}
        self.est = GripEstimator(k, wet_tyres=setup.get("tyres") == "wet")
        self.line = RaceLine(self.track, k, self.LINE_MARGIN, self.KERB_MARGIN)
        self.line.min_curvature(t0 + 0.5)
        # Per-point grip/roll used for lap-time estimates, kept up to date by the line itself.
        self.lt_mus = self._line_mus((LINE_MU[0], LINE_MU[1], 0.42))
        self.lt_rolls = self._line_rolls()
        self.line.listener = self._line_changed
        self.t_mincurv = time.perf_counter() - t0
        self.rng = random.Random(7)
        self.model = LapModel(self.line, self.lt_mus, self.lt_rolls, k, self.vcap)
        tries, acc, a, b = self._refine_init(t0 + self.INIT_BUDGET)
        self.init_info = (f"line: mincurv {self.t_mincurv * 1000:.0f} ms, refine {tries} tries / {acc} kept, "
                          f"model lap {a:.2f} -> {b:.2f} s, init {1000 * (time.perf_counter() - t0):.0f} ms")
        log(self.init_info)
        self.bplan = BoostPlan(k)
        self.bplan.build(self.line, self.model)
        self.env = None
        self.env_key = None
        self.env_pending = False
        self.env_surf_mus = None
        self._build_env(0.0, force=True)
        self.laps = int(init.get("laps", 1) or 1)
        self.prev_energy = None
        self.regen_gain = 0.0
        self.regen_dist = 0.0
        self.prev_dist = 0.0
        self.probe = []  # pending probe steers
        self.probe_done = [False, False]
        self.seg_hint = -1
        self.refine_tries = 0
        self.refine_kept = 0
        self.sup_scale = 1.0
        self.sup_next = 0
        self.sup_fail = 0
        self.cur_s = 0.0
        self.cur_dist = 0.0
        self.tick_no = 0
        self.last_boost = 0
        self.final_thr = None
        self.final_thr_tick = 0
        self.pending_bump = None
        self.rain_hist = []
        self.rivals = ()
        self.rival_hint = {}
        self.rival_speed = {}
        self.offset_target = 0.0
        self.offset_cmd = 0.0
        self.first_tick = True
        self.refiner = self._refiner()

    # ------------------------------------------------------------------ line / envelope
    def _line_mus(self, mus_surface):
        line = self.line
        ka = mus_surface[0] * self.k.KERB_GRIP
        surf = self.track.surfaces
        return [ka if line.on_kerb(i) else mus_surface[surf[i]] for i in range(line.n)]

    def _line_rolls(self):
        line = self.line
        roll = self.k.ROLL
        surf = self.track.surfaces
        return [roll[3] if line.on_kerb(i) else roll[surf[i]] for i in range(line.n)]

    def _line_changed(self, c, w):
        line = self.line
        n = line.n
        ka = LINE_MU[0] * self.k.KERB_GRIP
        roll = self.k.ROLL
        surf = self.track.surfaces
        for d in range(-w, w + 1):
            i = (c + d) % n
            kerb = line.on_kerb(i)
            self.lt_mus[i] = ka if kerb else LINE_MU[surf[i]] if surf[i] < 2 else 0.42
            self.lt_rolls[i] = roll[3] if kerb else roll[surf[i]]

    RAIN_LOOKAHEAD = 80  # ticks: the speeds are planned for the rain this far ahead if it grows

    def _update_rain(self, raw, tick):
        """Rain from the tick message (0 if missing or odd). The speed plan uses the rain expected
        RAIN_LOOKAHEAD ticks ahead while it grows, rounded up to 0.05 so that the envelope is not
        rebuilt every few ticks."""
        try:
            w = float(raw)
        except (TypeError, ValueError):
            w = 0.0
        if not math.isfinite(w):
            w = 0.0
        w = min(1.0, max(0.0, w))
        hist = self.rain_hist
        hist.append(w)
        if len(hist) > 21:
            del hist[0]
        slope = (hist[-1] - hist[0]) / (len(hist) - 1) if len(hist) > 1 else 0.0
        plan = w + max(0.0, slope) * self.RAIN_LOOKAHEAD
        if plan > 0.0:
            plan = min(1.0, math.ceil(plan / 0.05 - 1e-9) * 0.05)
        self.est.set_rain(w, plan)

    def _remaining_laps(self, lap, s_c):
        """Laps still to drive, as a fraction (from the centerline position)."""
        L = self.tm.length
        frac = s_c / L if L > 0 else 0.0
        if lap <= 0:
            return self.laps + (1.0 - frac if frac > 0.5 else 0.0)
        return max(0.0, self.laps - (lap - 1) - frac)

    def _try_bump(self, c):
        """One random bump around c, judged by the incremental lap model (kept if faster)."""
        line, model = self.line, self.model
        c, w, amp, use_kerb = line.random_bump(self.rng, c)
        n = line.n
        # Remembered before anything changes, so an interrupted try can be undone (repair()).
        self.pending_bump = ({(c + d) % n: line.e[(c + d) % n] for d in range(-w, w + 1)}, c, w)
        old = line.apply_bump(c, w, amp, use_kerb)
        before = model.total
        if model.update(c, w) < before - 1e-6:
            model.commit()
            self.pending_bump = None
            return True
        line.undo_bump(old, c, w)
        model.undo()
        self.pending_bump = None
        return False

    def repair(self):
        """After a tick was cut off by the watchdog: undo a half-done line change and restart
        the background work from a consistent state (a few ms, done after answering)."""
        line = self.line
        if self.pending_bump is not None:
            old, c, w = self.pending_bump
            self.pending_bump = None
            line.undo_bump(old, c, w)
        line.update_arc()
        line.best_time = self.model.full()
        self.refiner = self._refiner()
        self.env_pending = True

    def _refine_init(self, deadline, max_tries=10 ** 9):
        line = self.line
        a = self.model.total
        tries = acc = 0
        n = line.n
        rng = self.rng
        while tries < max_tries and time.perf_counter() < deadline:
            tries += 1
            acc += self._try_bump(rng.randrange(n))
        line.update_geometry()
        line.best_time = self.model.full()
        return tries, acc, a, line.best_time

    ENV_REBUILD_TICKS = 20  # rebuild the driving envelope at most this often after line changes
    AHEAD_MIN = 400.0       # in-race bumps only this far ahead of the car (beyond the supervisor)

    def _refiner(self):
        """In-race line refinement (generator, one small step per next()). Bumps are only tried
        well ahead of the car; the driving envelope is rebuilt in chunks between tries, at most
        every ENV_REBUILD_TICKS ticks, and swapped in at once."""
        line = self.line
        rng = self.rng
        dirty_since = None
        while True:
            line_due = dirty_since is not None and self.tick_no - dirty_since >= self.ENV_REBUILD_TICKS
            if line_due or self.env_pending:
                self.env_pending = False
                if line_due:
                    dirty_since = None
                    line.update_arc()
                tg = self._tyre_ahead(self.cur_dist)
                ver = self.est.version
                surf_mus = self.est.mus()
                mus = self._line_mus(surf_mus)
                yield
                rolls = self._line_rolls()
                yield
                env = yield from envelope_steps(line.curv, line.ds, mus, self.k, tg, self.CS, self.BS,
                                                self.vcap, rolls, 120)
                self.env, self.env_mus, self.env_key = env, mus, (ver, round(tg, 3))
                self.env_surf_mus = tuple(surf_mus)
                if line_due:
                    line.best_time = self.model.total
                    yield
                    self.bplan.build(line, self.model)
                yield
                continue
            c = rng.randrange(line.n)
            ahead = (line.arc[c] - self.cur_s) % line.length
            if self.AHEAD_MIN <= ahead <= line.length - 80:
                self.refine_tries += 1
                if self._try_bump(c):
                    self.refine_kept += 1
                    if dirty_since is None:
                        dirty_since = self.tick_no
            yield

    TICK_BUDGET = 0.0065  # seconds per tick for planning (rollouts); 20 ms is the hard limit
    SUP_UNTIL = 0.012      # hard stop for a supervisor rollout (then the safest scale is used)
    REFINE_UNTIL = 0.006   # line refinement only runs before this point of the tick
    TYRE_LOOKAHEAD = 300.0  # the envelope uses the tyre grip this far ahead (wear, cliff)

    def _tyre_ahead(self, distance):
        return P.tyre_grip(self.k, distance + self.TYRE_LOOKAHEAD)

    def _build_env(self, distance, force=False):
        """Keeps the driving envelope up to date. A grip estimate that dropped is applied at once;
        anything else (tyre wear, higher estimates) is rebuilt in the background by the refiner."""
        tg = self._tyre_ahead(distance)
        key = (self.est.version, round(tg, 3))
        if not force and key == self.env_key:
            return
        surf_mus = self.est.mus()
        old = self.env_surf_mus
        # Unsafe now: the grip at this tick's rain is below what the envelope was built for.
        est = self.est
        now = [est.mu_at(q, est.rain) for q in range(3)]
        dropped = old is None or any(a < b * 0.995 for a, b in zip(now, old))
        if not force and not dropped and self.tick_no > 20:
            self.env_pending = True
            return
        self.env_key = key
        self.env_surf_mus = tuple(surf_mus)
        mus = self._line_mus(surf_mus)
        self.env_mus = mus
        self.env = envelope(self.line.curv, self.line.ds, mus, self.k, tg, self.CS, self.BS, self.vcap,
                            self._line_rolls())

    def _env_at(self, s):
        j, f = self.line.index_at(s)
        jn = (j + 1) % self.line.n
        return self.env[j] + (self.env[jn] - self.env[j]) * f

    def _curv_at(self, s):
        """Line curvature at s, smoothed over the neighbouring points."""
        j, f = self.line.index_at(s)
        n = self.line.n
        c = self.line.curv
        a = (c[j - 1] + 2 * c[j] + c[(j + 1) % n]) * 0.25
        b = (c[j] + 2 * c[(j + 1) % n] + c[(j + 2) % n]) * 0.25
        return a + (b - a) * f

    # ------------------------------------------------------------------ main
    def drive(self, msg):
        t_start = time.perf_counter()
        self.deadline = t_start + self.TICK_BUDGET  # all optional planning stops here
        prof = self.prof = [('start', t_start)]
        me = None
        for c in msg.get("cars", ()):
            if c.get("id") == self.me:
                me = c
                break
        if me is None:
            return 0.0, 0.0, 0, None
        k = self.k
        tick = msg.get("tick", 0)
        x, y, h = me["x"], me["y"], me["heading"]
        vx, vy = me["vx"], me["vy"]
        speed = math.hypot(vx, vy)
        ch, sh = math.cos(h), math.sin(h)
        v_long = vx * ch + vy * sh
        dist = me.get("distance", 0.0)
        surface = me.get("surface", 0)
        damage = me.get("damage", 0.0)

        self.est.update(me, self.track)
        self._update_rain(msg.get("rain", 0.0), tick)
        self._build_env(dist)
        tg = P.tyre_grip(k, dist)

        # Centerline position (checkpoints, recovery) and line position (driving).
        p = self.track.project(x, y, self.seg_hint)
        self.seg_hint = p.seg
        s_c = self.tm.s_of(p.seg, p.t)
        j, t, s, lat, _ = self.line.project(x, y, p.seg)

        ncp = me.get("nextCheckpoint", 0)
        if ncp != self.last_cp:
            self.last_cp = ncp
            self.last_cp_tick = tick
        no_progress = tick - self.last_cp_tick
        cp_list = self.tm.cp_index
        cp_s = self.tm.arc[cp_list[ncp % len(cp_list)]] if cp_list else 0.0
        to_cp = self.tm.ahead(s_c, cp_s)
        missed_cp = to_cp > self.tm.length - 150 and self.tm.length - to_cp > 8

        # Grip available right now (what the engine will use in this tick's step 3/6).
        mu_s = self.est.mu(surface) if surface < 3 else self.est.mu(0) * k.KERB_GRIP
        df = max(k.GRIP_FLOOR, 1 + k.DOWNFORCE * v_long * v_long)
        mu_g = mu_s * tg * df * k.G

        # ---- speed target ----
        s_next = s + max(speed, 0.0) * k.DT
        vt = self._env_at(s_next)
        follow = self._follow_limit(msg, me, x, y, h, speed)
        if follow < vt:
            vt = follow
        wall_room = self.track.wall_distance(p) - p.dist
        if surface == P.SURFACE_GRASS:
            vt = min(vt, 14.0)
        if no_progress > self.stall_ticks // 3:
            vt = min(vt, 9.0)

        prof.append(('pre', time.perf_counter()))
        # ---- racecraft: predicted rivals, lateral offset for passing / staying clear ----
        self.rivals = self._predict_rivals(msg, s_c) if len(msg.get("cars", ())) > 1 else ()
        if self.first_tick:
            self.first_tick = False
            # Start in our own grid lane; join the line when the rollouts say it is clear.
            self.offset_target = self.offset_cmd = max(-6.0, min(6.0, lat))
        racing = self.rec_left <= 0 and not missed_cp and surface != P.SURFACE_GRASS
        sup_due = racing and (tick >= self.sup_next or self.sup_scale < 1.0)
        if racing and (self.rivals or self.offset_target != 0.0) and tick % 3 == 1:
            # One planner per tick: the supervisor runs on the next tick (this one keeps its scale).
            self._choose_offset(me, surface, p.seg, j, self.rivals)
            if sup_due:
                sup_due = False
                self.sup_next = tick + 1
        tgt = self.offset_target
        if tgt != 0.0:
            ln = self.line
            tgt = max(min(0.0, ln.lo_kerb[j] - ln.e[j]), min(max(0.0, ln.hi_kerb[j] - ln.e[j]), tgt))
        d_off = tgt - self.offset_cmd
        rate = 0.12 + 0.004 * speed
        self.offset_cmd += max(-rate, min(rate, d_off))
        if abs(self.offset_cmd) < 0.05 and self.offset_target == 0.0:
            self.offset_cmd = 0.0
        lat_c = lat - self.offset_cmd

        prof.append(('race', time.perf_counter()))
        # ---- supervisor: simulate the controller ahead and slow down if it would go wrong ----
        if racing:
            if sup_due:
                self.sup_scale = self._supervise(me, surface, p.seg, self.sup_scale)
                if self.sup_scale <= self.SUP_SCALES[-1] and self.offset_target != 0.0:
                    # Even the slowest plan fails beside the line: move back towards it.
                    self.offset_target = 0.0 if abs(self.offset_target) < 1.0 else 0.5 * self.offset_target
                self.sup_next = tick + 3
            vt *= self.sup_scale

        prof.append(('sup', time.perf_counter()))
        kff = self._curv_at(s + 0.5 * speed * k.DT)
        throttle, steer, a_side = self.ctrl.command(x, y, h, vx, vy, damage, self.line, j, t, lat_c, kff, vt, mu_g)

        # ---- grip probe: two opposite steering pulses past the yaw clamp ----
        others_near = self._others_near(msg, x, y, 12.0)
        if self.probe:
            steer = self.probe.pop(0)
        elif surface in (0, 1) and not self.probe_done[surface] and not self.est.known(surface):
            if (9.0 < speed < 35.0 and abs(kff) < 0.004 and abs(lat) < 1.0 and not others_near
                    and abs(self._curv_at(s + 20)) < 0.006 and tick > 5):
                need = 1.4 * k.YAW_GRIP * 1.25 * k.G / max(v_long, 1.0)
                sp = min(1.0, need / (k.YAW_MAX * min(1.0, v_long / k.YAW_FULL_SPEED)))
                steer = sp
                self.probe = [-sp]
                self.probe_done[surface] = True

        # Brake probe: when braking anyway on a surface with unknown grip, brake fully for one
        # tick. 14 m/s^2 always exceeds mu*G there, so the friction circle saturates: exact mu.
        if (not self.probe and surface in (0, 1) and not self.est.known(surface) and throttle < -0.25
                and not others_near and v_long > 8.0):
            throttle = -1.0

        # ---- boost ----
        boost = 0
        energy = me.get("energy", 0.0)
        rem_laps = self._remaining_laps(me.get("lap", 0), s_c)
        if self.prev_energy is not None and not k.overboost:
            gain = energy - self.prev_energy
            if gain > 0 and not self.last_boost:
                self.regen_gain += gain
            self.regen_dist += max(0.0, dist - self.prev_dist)
            if self.regen_dist > 600:
                self.bplan.regen_lap = self.regen_gain / self.regen_dist * self.tm.length
        self.prev_energy, self.prev_dist = energy, dist
        if (throttle >= 0.999 and surface in (0, 1, 3) and v_long < k.REV_LIMIT_SPEED - 0.5
                and self._env_at(s + 30) > speed + 1.0 and abs(lat_c) < 2.0):
            jb = self.line.index_at(s)[0]
            if k.overboost:
                if energy >= 1.0 and not me.get("boostActive") and self.bplan.overboost(jb, rem_laps):
                    boost = 1
            else:
                final_thr = None
                if rem_laps < 1.0:
                    if tick >= self.final_thr_tick or self.final_thr is None:
                        self.final_thr = self.bplan.final_threshold(jb, energy, self.model.v, self.line.ds)
                        self.final_thr_tick = tick + 10
                    final_thr = self.final_thr
                if self.bplan.hybrid(jb, energy, rem_laps, final_thr):
                    boost = 1

        # ---- missed checkpoint: back to it along the centerline, slowly ----
        if missed_cp:
            tx, ty = self.tm.point_at(cp_s - 15.0)
            alpha = wrap(math.atan2(ty - y, tx - x) - h)
            steer = max(-1.0, min(1.0, 2.0 * alpha))
            throttle = 0.5 if speed < 6 else -0.3
            boost = 0

        prof.append(('mid', time.perf_counter()))
        # ---- recovery (baseline planner) ----
        direction = -1.0 if missed_cp else 1.0
        track_dir = math.atan2(self.tm.ty[p.seg], self.tm.tx[p.seg]) + (math.pi if missed_cp else 0.0)
        head_err = wrap(h - track_dir)
        if speed < 1.0 and throttle > 0:
            self.stuck_ticks += 1
        else:
            self.stuck_ticks = 0
        off_line = abs(lat_c) > 3.0
        grass_bad = surface == P.SURFACE_GRASS and (speed < 8.0 or abs(head_err) > 0.5 or off_line)
        trouble = (grass_bad or self.stuck_ticks > 10
                   or (abs(head_err) > 0.7 and speed < 15) or (wall_room < 1.5 and speed < 6))
        self.rec_cooldown -= 1
        if self.rec_left <= 0 and trouble and self.rec_cooldown <= 0:
            plan = self._plan_recovery(me, surface, s_c, direction)
            self.rec_cooldown = self.REPLAN
            if plan is not None:
                self.rec_cmd, self.rec_left = plan
        if self.rec_left > 0:
            self.rec_left -= 1
            throttle, steer = self.rec_cmd
            boost = 0
            self.probe = []

        self.last_boost = boost
        self.est.remember(me, (throttle, steer, boost), others_near)

        # ---- spare time: keep improving the line away from the car ----
        prof.append(('rec', time.perf_counter()))
        self.cur_s = s
        self.cur_dist = dist
        self.tick_no = tick
        if tick > 20 and self.rec_left <= 0:
            # Spend up to ~0.8 ms on the line in small steps (at least one step per tick).
            now = time.perf_counter()
            stop = min(now + 0.0008, t_start + self.REFINE_UNTIL)
            while now < stop:
                next(self.refiner)
                now = time.perf_counter()

        prof.append(('ref', time.perf_counter()))
        draw = None
        if tick % 5 == 0:
            draw = self._drawing(x, y, s, speed, vt, j)
        return throttle, steer, boost, draw

    # ------------------------------------------------------------------ supervisor
    SUP_SCALES = (1.0, 0.97, 0.94, 0.90, 0.85, 0.78)
    SUP_HORIZON = 50

    # ------------------------------------------------------------------ racecraft
    RIVAL_AHEAD = 140.0   # rivals this far ahead (along the track) are predicted
    RIVAL_BEHIND = 12.0   # ... and this far behind (alongside soon)
    PRED_STEP = 2         # predicted positions every 2 ticks

    def _predict_rivals(self, msg, s_me):
        """Each nearby active rival as (positions, speeds, ahead_m) over the horizon: it keeps
        its lateral place on the track and its speed changes as it did in the last tick."""
        tm = self.tm
        DT = self.k.DT
        out = []
        steps = self.SUP_HORIZON // self.PRED_STEP + 2
        for o in msg.get("cars", ()):
            oid = o.get("id")
            if oid == self.me or o.get("finished") or o.get("dnf"):
                continue
            hint = self.rival_hint.get(oid, -1)
            p = self.track.project(o["x"], o["y"], hint)
            self.rival_hint[oid] = p.seg
            so = tm.s_of(p.seg, p.t)
            rel = (so - s_me) % tm.length
            if rel > tm.length - self.RIVAL_BEHIND:
                rel -= tm.length
            spd = math.hypot(o["vx"], o["vy"])
            prev = self.rival_speed.get(oid)
            self.rival_speed[oid] = spd
            if rel > self.RIVAL_AHEAD or rel < -self.RIVAL_BEHIND:
                continue
            tx, ty = tm.tx[p.seg], tm.ty[p.seg]
            off = (o["x"] - p.px) * -ty + (o["y"] - p.py) * tx
            v = max(0.0, o["vx"] * tx + o["vy"] * ty)
            acc = 0.0 if prev is None else max(-8.0, min(4.0, (spd - prev) / DT))
            pos, spds = [], []
            sm = so
            for q in range(steps):
                pos.append(tm.point_at(sm, off))
                spds.append(v)
                for _ in range(self.PRED_STEP):
                    v = max(0.0, v + acc * DT)
                    sm += v * DT
            out.append((pos, spds, rel))
        return out

    def _choose_offset(self, me, surface, seg, j, rivals):
        """Lateral offset from the line (left +) for the next ticks: the candidate whose rollout
        gets furthest without contact or leaving the track. Prefers the current one, then 0."""
        start = time.perf_counter()
        line = self.line
        base = P.Car(self.k, me["x"], me["y"], me["heading"], me["vx"], me["vy"], me.get("energy", 0.0),
                     me.get("damage", 0.0), me.get("distance", 0.0))
        left = line.hi[j] - line.e[j]
        right = line.e[j] - line.lo[j]
        if not rivals:
            # Nobody near: back onto the line (the change is rate-limited, and the supervisor
            # slows the car down if the way back needs it).
            self.offset_target = 0.0
            return
        cands = [self.offset_target, 0.0]
        if rivals:
            for d in (3.5, 6.0):
                if left >= d - 0.5:
                    cands.append(min(d, left))
                if right >= d - 0.5:
                    cands.append(-min(d, right))
        best, best_prog = None, -1.0
        seen = []
        for d in cands:
            if any(abs(d - x) < 0.5 for x in seen):
                continue
            seen.append(d)
            ok, prog = self._rollout(base, surface, seg, 1.0, d, rivals, True)
            if ok is None:
                break
            if ok:
                bonus = 1.0 if d == 0.0 else (0.4 if d == self.offset_target else 0.0)
                if prog + bonus > best_prog:
                    best, best_prog = d, prog + bonus
            if time.perf_counter() > min(start + 0.003, self.deadline):
                break
        if best is not None:
            self.offset_target = best

    def _supervise(self, me, surface, seg, prev):
        """Largest speed scale whose simulated future (controller + exact physics, estimated
        grip) stays on the track and close to the line. Starts one step above the previous
        choice; time-guarded (4 ms), falling back to the safest scale."""
        start = time.perf_counter()
        base = P.Car(self.k, me["x"], me["y"], me["heading"], me["vx"], me["vy"], me.get("energy", 0.0),
                     me.get("damage", 0.0), me.get("distance", 0.0))
        scales = self.SUP_SCALES
        first = 0
        for q, sc in enumerate(scales):
            if sc <= prev + 1e-9:
                first = max(0, q - 1)
                break
        stop_at = self.deadline - self.TICK_BUDGET + self.SUP_UNTIL
        for sc in scales[first:]:
            ok = self._rollout(base, surface, seg, sc, self.offset_cmd, self.rivals, stop_at=stop_at)[0]
            if ok:
                return sc
            if ok is None:
                break  # out of time before knowing: the safest scale
            if time.perf_counter() > min(start + 0.004, self.deadline):
                break
        self.sup_fail += 1
        return scales[-1]

    def _rollout(self, base, surface, seg, scale, offset, rivals, behind=False, stop_at=None):
        """Simulates the controller (exact physics, estimated grip) at speed scale `scale`,
        `offset` metres beside the line, following predicted rivals. Returns (ok, metres driven).
        Not ok: off the asphalt, a wall, far from the target, or closer to a rival ahead than
        two car radii plus a margin that grows with time."""
        k = self.k
        car = base.copy()
        R2 = 2 * k.CAR_RADIUS
        brake = 0.5 * self.est.mu(0) * k.G
        step = self.PRED_STEP
        live = [r for r in rivals if -4.0 < r[2] < 100.0]
        off_cur = self.offset_cmd
        tr = self.track
        line = self.line
        mus = self.est.mus()
        surf = surface
        p_seg = seg
        ctrl = self.ctrl
        DT = k.DT
        if stop_at is None:
            stop_at = self.deadline
        for m in range(self.SUP_HORIZON):
            if m % 10 == 9 and time.perf_counter() > stop_at:
                return None, 0.0
            h = car.heading
            c, sn = math.cos(h), math.sin(h)
            v_long = car.vx * c + car.vy * sn
            speed = math.hypot(car.vx, car.vy)
            j, t, s, lat, _ = line.project(car.x, car.y, p_seg)
            rate = 0.12 + 0.004 * speed
            off_cur += max(-rate, min(rate, offset - off_cur))
            lat -= off_cur
            vt = self._env_at(s + speed * DT) * scale
            if live:
                q = m // step
                margin = (1.1 + 0.03 * m) if behind else (0.6 + 0.025 * m)
                for pos, spds, _rel in live:
                    ox, oy = pos[q]
                    dx, dy = ox - car.x, oy - car.y
                    ahead = dx * c + dy * sn
                    # The supervisor only answers for cars in front; the passing choice also
                    # keeps clear of cars alongside and just behind.
                    if (behind or ahead > 0.5) and dx * dx + dy * dy < (R2 + margin) ** 2:
                        return False, 0.0
                    if 0 < ahead < 50:
                        side = -dx * sn + dy * c
                        if abs(side) < R2 + 1.0:
                            gap = ahead - R2 - 2.0
                            vo = spds[q]
                            lim = math.sqrt(vo * vo + 2 * brake * gap) if gap > 0 else max(vo - 1.0, 0.0)
                            if lim < vt:
                                vt = lim
            mu_s = mus[surf] if surf < 3 else mus[0] * k.KERB_GRIP
            df = 1 + k.DOWNFORCE * v_long * v_long
            if df < k.GRIP_FLOOR:
                df = k.GRIP_FLOOR
            mu_g = mu_s * P.tyre_grip(k, car.distance) * df * k.G
            kff = self._curv_at(s + 0.5 * speed * DT)
            thr, st, _ = ctrl.command(car.x, car.y, h, car.vx, car.vy, car.damage, line, j, t, lat, kff, vt, mu_g)
            surf, impact, p = P.step_solo(car, thr, st, 0.0, tr, mus, surf, p_seg)
            p_seg = p.seg
            # Fail: off the asphalt (kerb only where the line itself uses it), or far off the line.
            if surf == P.SURFACE_GRASS or impact > 0:
                return False, 0.0
            if p.dist > p.width / 2 + 0.3 and surf != P.SURFACE_KERB:
                return False, 0.0
            if abs(lat) > 2.5:
                return False, 0.0
        return True, car.distance - base.distance

    # ------------------------------------------------------------------ helpers
    def _others_near(self, msg, x, y, r):
        for o in msg.get("cars", ()):
            if o.get("id") == self.me or o.get("finished") or o.get("dnf"):
                continue
            if abs(o["x"] - x) < r and abs(o["y"] - y) < r:
                return True
        return False

    def _drawing(self, x, y, s, speed, vt, j):
        line = self.line
        n = line.n
        parts = []
        prev = None
        for q in range(0, 36, 3):
            i = (j + q) % n
            pt = (line.px[i], line.py[i])
            if prev:
                parts.append(f"line {prev[0]:.1f} {prev[1]:.1f} {pt[0]:.1f} {pt[1]:.1f} #4cc3ff")
            prev = pt
        mus = self.est.mus()
        parts.append(f"say {speed * 3.6:.0f}/{vt * 3.6:.0f} mu {mus[0]:.3f}/{mus[1]:.3f}"
                     f"{' REC' if self.rec_left > 0 else ''}")
        return "@ " + "; ".join(parts)
