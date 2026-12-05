"""Where to spend boost.

Hybrid: energy is scarce (the battery is rarely full), so spend it where a second of boost
saves the most time. One tick of boost at point i adds dv = a_extra * DT to the speed, and that
extra speed is carried until the car next has to brake or reaches the rev limit (the "merge"
point). The time saved is about dv * sum(ds / v^2) up to there. a_extra is what the friction
circle leaves after the engine, and it shrinks with speed (BOOST_POWER / v).

The budget: (energy now + regen expected in the rest of the race) spread over the remaining
laps. The threshold is the value at which the best points of one lap add up to that many
seconds. As the finish gets near the budget per lap grows, so the threshold falls to 0 and
nothing is left in the battery at the line.

Overboost: a push lasts 3 s whatever happens, then recharges. Start it at the beginning of a
long acceleration, or whenever it is ready and the race is nearly over.
"""

import math


class BoostPlan:
    def __init__(self, k):
        self.k = k
        self.w = None
        self.acc_t = None
        self.cum_w = []   # values, ascending
        self.cum_t = []   # seconds of points with a value >= cum_w[q]
        self.regen_lap = 0.0
        self.lap_time = 60.0

    def build(self, line, model):
        """Values from the lap model's forward speeds (no boost)."""
        k = self.k
        n = line.n
        v, env, ds, curv, mus = model.v, model.env, line.ds, line.curv, model.mus
        rev = k.REV_LIMIT_SPEED
        G, D, floor = k.G, k.DOWNFORCE, k.GRIP_FLOOR
        limited = [v[i] >= env[i] * 0.999 or v[i] >= rev * 0.995 for i in range(n)]
        # Integral of ds/v^2 and the time up to the next limited point, backwards round the loop.
        start = next((i for i in range(n) if limited[i]), 0)
        integ = [0.0] * n
        acc_t = [0.0] * n
        I = T = 0.0
        for q in range(n):
            i = (start - q) % n
            vi = max(v[i], 1.0)
            j = (i + 1) % n
            if limited[j]:
                I = T = 0.0
            I += ds[i] / (vi * vi)
            T += ds[i] / vi
            integ[i] = I
            acc_t[i] = T
        w = [0.0] * n
        regen = 0.0
        for i in range(n):
            vi = v[i]
            j = (i + 1) % n
            if v[j] < vi:
                regen += vi - v[j]
            if limited[i] or vi >= rev:
                continue
            vv = vi if vi > 1.0 else 1.0
            engine = min(k.ENGINE_ACCEL, k.ENGINE_POWER / vv)
            if k.overboost:
                extra = engine * k.OVERBOOST_SHARE
            else:
                extra = min(k.BOOST_ACCEL, k.BOOST_POWER / vv)
            df = 1 + D * vi * vi
            if df < floor:
                df = floor
            mg = mus[i] * G * df
            lat = vi * vi * abs(curv[i])
            room = math.sqrt(mg * mg - lat * lat) if lat < mg else 0.0
            use = room - engine
            if use <= 0:
                continue
            if use > extra:
                use = extra
            w[i] = use * integ[i]
        self.w, self.acc_t = w, acc_t
        # Seconds of the lap at or above each value.
        pts = sorted(((w[i], ds[i] / max(v[i], 1.0)) for i in range(n) if w[i] > 0), reverse=True)
        cw, ct = [], []
        acc = 0.0
        for val, dt in pts:
            acc += dt
            cw.append(val)
            ct.append(acc)
        cw.reverse()
        ct.reverse()
        self.cum_w, self.cum_t = cw, ct
        self.lap_time = model.total
        # Brakes take back most of the speed lost (drag does the rest).
        self.regen_lap_model = 0.85 * regen * k.BOOST_REGEN
        if self.regen_lap <= 0:
            self.regen_lap = self.regen_lap_model

    def threshold(self, energy, rem_laps):
        """Smallest value worth a tick of hybrid boost now."""
        k = self.k
        if not self.cum_w or k.BOOST_DRAIN <= 0:
            return 0.0
        rem = max(rem_laps, 1e-3)
        budget_s = (energy + self.regen_lap * rem) / (k.BOOST_DRAIN * rem)  # seconds per lap
        if energy > 0.97:
            return 0.0  # the battery would overflow: use it anywhere it helps
        if budget_s >= self.cum_t[0]:
            return 0.0
        # cum_t is descending as the value ascends: find the value where it reaches budget_s.
        lo, hi = 0, len(self.cum_t) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.cum_t[mid] >= budget_s:
                lo = mid
            else:
                hi = mid - 1
        return self.cum_w[lo]

    def final_threshold(self, i_now, energy, v_now_list, ds):
        """Last lap: the exact points left before the line (index 0), best first."""
        n = len(self.w)
        pts = sorted(((self.w[i], ds[i] / max(v_now_list[i], 1.0)) for i in range(i_now, n) if self.w[i] > 0),
                     reverse=True)
        regen_left = self.regen_lap * (n - i_now) / n
        budget_s = (energy + regen_left) / self.k.BOOST_DRAIN
        acc = 0.0
        for val, dt in pts:
            acc += dt
            if acc >= budget_s:
                return val
        return 0.0

    def hybrid(self, i, energy, rem_laps, final_thr=None):
        if self.w is None or energy <= 0:
            return False
        w = self.w[i]
        thr = final_thr if final_thr is not None else self.threshold(energy, rem_laps)
        return w > 0 and w >= thr

    def overboost(self, i, rem_laps):
        if self.acc_t is None:
            return False
        if self.w[i] <= 0:
            return False
        rem_time = rem_laps * self.lap_time
        return self.acc_t[i] >= 1.6 or rem_time < 4.0 or (self.acc_t[i] >= 0.8 and rem_time < 12.0)
