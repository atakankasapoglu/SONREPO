"""Hidden grip estimation by inverting the exact physics.

Every tick we know the state before (previous message), our command, and the state after.
Two situations reveal mu exactly (no noise: the simulation is deterministic):

1. Yaw clamp (step 3): if the heading changed less than steer*YAW_MAX*turnScale asked for,
   the change IS gripYaw*DT, and gripYaw = YAW_GRIP*mu*G/max(|vLong|,1).
2. Friction circle saturated (step 6): the velocity change, after undoing drag/roll (step 9),
   gives the scale = SLIDE_FACTOR*mu*G/total, hence mu.

mu here is the total grip; dividing by tyre grip (from distance) and downforce gives the
surface value (kerb: asphalt * KERB_GRIP). Ticks with possible wall or car contact are skipped.
Unsaturated ticks only give lower bounds.

Rain: each sample is kept with the rain of its tick. A dry sample gives mu0; then any wet sample
gives the hidden rain loss L exactly. Without a dry sample, two samples at clearly different rain
give both. Until L is known, predictions use the end of its range that gives less grip.
"""

import math

import physics as P

LOW = [0.95, 0.55, 0.35]
HIGH = [1.15, 0.75, 0.50]
# Rain (RULES.md section 8): grip = mu0 * (1 - rain * L * f), L hidden per surface in these
# ranges, f = 0.3 with wet tyres, else 1.
LOSS = [(0.25, 0.40), (0.10, 0.20), (0.20, 0.30)]
WET_TYRE_LOSS = 0.3


class GripEstimator:
    def __init__(self, k, wet_tyres=False):
        self.k = k
        self.f = WET_TYRE_LOSS if wet_tyres else 1.0
        self.samples = [[], [], []]  # per surface (asphalt, gravel, grass): (rain, mu seen)
        self.dry = [[], [], []]      # dry samples, kept apart (they give mu0)
        self.lower = list(LOW)  # proven lower bounds of the dry mu0
        self.mu0 = [None, None, None]
        self.loss = [None, None, None]
        self.prev = None
        self.rain = 0.0       # rain this tick
        self.rain_plan = 0.0  # rain to plan the speeds for (now, or more if it is getting wetter)
        self.version = 0  # bumps whenever an estimate changes
        self.log = []

    # ------------------------------------------------------------------ model
    def _fit(self, s):
        """mu0 and L of surface s from its samples (exact physics: no noise)."""
        smp = self.samples[s]
        dry = sorted(self.dry[s][-7:])
        mu0 = dry[len(dry) // 2] if dry else None
        loss = None
        lo, hi = LOSS[s]
        f = self.f
        if mu0 is not None:
            ls = sorted((1 - m / mu0) / (f * w) for w, m in smp[-15:] if w >= 0.05)
            if ls:
                loss = min(hi, max(lo, ls[len(ls) // 2]))
        else:
            # Two samples at clearly different rain give both values.
            wet = smp[-15:]
            best = None
            for i in range(len(wet)):
                for j in range(i + 1, len(wet)):
                    (w1, m1), (w2, m2) = wet[i], wet[j]
                    if abs(w1 - w2) >= 0.1 and (best is None or abs(w1 - w2) > best[0]):
                        best = (abs(w1 - w2), w1, m1, w2, m2)
            if best is not None:
                _, w1, m1, w2, m2 = best
                den = f * (m1 * w2 - m2 * w1)
                if abs(den) > 1e-9:
                    L = min(hi, max(lo, (m1 - m2) / den))
                    loss = L
                    mu0 = m1 / (1 - f * L * w1)
        self.mu0[s], self.loss[s] = mu0, loss

    def mu_at(self, surface, w):
        """Surface mu at rain w: exact when known, else the safe end of the ranges."""
        f = self.f
        lo, hi = LOSS[surface]
        mu0, L = self.mu0[surface], self.loss[surface]
        if mu0 is not None:
            return mu0 * (1 - f * (L if L is not None else hi) * w)
        smp = self.samples[surface]
        if smp:
            w1, m1 = smp[-1]
            r_lo = (1 - f * lo * w) / (1 - f * lo * w1)
            r_hi = (1 - f * hi * w) / (1 - f * hi * w1)
            return m1 * min(r_lo, r_hi)
        return self.lower[surface] * (1 - f * hi * w)

    # Estimated surface mu now (used for this tick's grip).
    def mu(self, surface):
        return self.mu_at(surface, self.rain)

    def known(self, surface):
        """True when a probe would teach nothing new at the current rain."""
        smp = self.samples[surface]
        if not smp:
            return False
        if self.mu0[surface] is not None and (self.loss[surface] is not None or self.rain < 0.15):
            return True
        # Rain level unlike any sample's: a sample here pins down the rain loss.
        return any(abs(w - self.rain) < 0.12 for w, _ in smp[-15:])

    def mus(self):
        """Surface mu for planning speeds (at rain_plan)."""
        w = self.rain_plan
        return [self.mu_at(0, w), self.mu_at(1, w), self.mu_at(2, w)]

    def set_rain(self, w, w_plan):
        w = min(1.0, max(0.0, w))
        w_plan = min(1.0, max(w, w_plan))
        if w_plan != self.rain_plan:
            self.version += 1
        self.rain, self.rain_plan = w, w_plan

    def remember(self, me, cmd, others_near):
        """Call after deciding the command for this tick."""
        self.prev = (me, cmd, others_near, self.rain)

    def update(self, me, track):
        """Call at the start of a tick with our car's message."""
        if self.prev is None:
            return
        before, cmd, others_near, w = self.prev
        self.prev = None
        if others_near:
            return
        try:
            self._update(before, cmd, me, track, w)
        except (ValueError, ZeroDivisionError, OverflowError):
            pass

    def _add(self, surface, mu_total, before, v_long, how, w):
        k = self.k
        tg = P.tyre_grip(k, before.get("distance", 0.0))
        df = max(k.GRIP_FLOOR, 1 + k.DOWNFORCE * v_long * v_long)
        m = mu_total / (tg * df)
        if surface == P.SURFACE_KERB:
            m /= k.KERB_GRIP
            surface = P.SURFACE_ASPHALT
        if not (0.05 < m < 3.0):
            return
        old = (self.mu0[surface], self.loss[surface], self.mu(surface))
        self.samples[surface].append((w, m))
        if w <= 0.0:
            self.dry[surface].append(m)
            if len(self.dry[surface]) > 20:
                del self.dry[surface][:-20]
        if len(self.samples[surface]) > 50:
            del self.samples[surface][:-50]
        self._fit(surface)
        new = (self.mu0[surface], self.loss[surface], self.mu(surface))
        if old[0] != new[0] or old[1] != new[1] or abs(old[2] - new[2]) > 1e-4:
            self.version += 1
        if len(self.log) < 40:
            self.log.append(f"mu[{surface}]={m:.5f} rain {w:.2f} ({how}, v={v_long:.1f})")

    def _update(self, b, cmd, a, track, w):
        k = self.k
        DT, G = k.DT, k.G
        surface = b.get("surface", 0)
        if surface not in (0, 1, 2, 3):
            return
        h0, h1 = b["heading"], a["heading"]
        vx0, vy0 = b["vx"], b["vy"]
        f0x, f0y = math.cos(h0), math.sin(h0)
        v_long0 = vx0 * f0x + vy0 * f0y
        if abs(v_long0) < 2.0:
            return
        # Did we touch the wall this tick? Then the velocity was changed by it: skip.
        p = track.project(a["x"], a["y"])
        if p.dist >= track.wall_distance(p) - 1e-6:
            return
        throttle, steer, boost = cmd
        throttle = P.clamp(throttle, -1.0, 1.0)
        steer = P.clamp(steer, -1.0, 1.0)

        # 1. Yaw clamp.
        turn_scale = min(1.0, abs(v_long0) / k.YAW_FULL_SPEED)
        asked = steer * k.YAW_MAX * turn_scale
        dh = P.wrap_angle(h1 - h0)
        got = dh / DT * (1.0 if v_long0 > 0 else -1.0)
        if abs(asked) > abs(got) + 1e-7 and abs(got) > 1e-6 and asked * got > 0:
            grip_yaw = abs(got)
            mu_total = grip_yaw * max(abs(v_long0), 1.0) / (k.YAW_GRIP * G)
            self._add(surface, mu_total, b, v_long0, "yaw", w)

        # 2. Friction circle: replay steps 4-9 with the observed heading.
        fx, fy = math.cos(h1), math.sin(h1)
        nx, ny = -fy, fx
        v_long = vx0 * fx + vy0 * fy
        v_side = vx0 * nx + vy0 * ny
        braking = throttle < 0 and v_long > 0.5
        power = 1 - k.DAMAGE_POWER_LOSS * b.get("damage", 0.0)
        v = max(abs(v_long), 1.0)
        revs = 1 if v_long < k.REV_LIMIT_SPEED else 0
        engine = min(k.ENGINE_ACCEL, k.ENGINE_POWER / v) * revs
        bst = P.clamp(boost or 0.0, 0.0, 1.0)
        if throttle <= 0 or b.get("energy", 0.0) <= 0:
            bst = 0.0
        if k.overboost:
            pushing = bool(b.get("boostActive")) or (bst > 0 and b.get("energy", 0.0) >= 1.0)
            extra = min(k.ENGINE_ACCEL, k.ENGINE_POWER / v) * k.OVERBOOST_SHARE * revs
            bst = (1.0 if throttle > 0 else 0.0) if pushing else 0.0
        else:
            extra = min(k.BOOST_ACCEL, k.BOOST_POWER / v) * revs
        if throttle >= 0:
            a_long = (throttle * engine + bst * extra) * power
        elif braking:
            a_long = throttle * k.BRAKE_ACCEL
        else:
            a_long = throttle * k.REVERSE_ACCEL
        a_side = -v_side / DT
        total = math.sqrt(a_long * a_long + a_side * a_side)
        if total < 1.0:
            return
        # Undo drag and roll: |v1| = u (1 - (DRAG u + roll) DT), u = speed before step 9.
        roll = k.ROLL[surface]
        v1x, v1y = a["vx"], a["vy"]
        s1 = math.hypot(v1x, v1y)
        A = k.DRAG * DT
        B = 1 - roll * DT
        disc = B * B - 4 * A * s1
        if disc < 0 or s1 < 0.5:
            return
        u = (B - math.sqrt(disc)) / (2 * A) if A > 0 else s1 / B
        pre_x, pre_y = v1x * u / s1, v1y * u / s1
        pl = pre_x * fx + pre_y * fy
        ps = pre_x * nx + pre_y * ny
        if braking and pl <= 1e-9:
            return  # "braking never reverses" clamp hides the true value
        got_long = (pl - v_long) / DT
        got_side = (ps - v_side) / DT
        # Same scale on both axes; use the larger requested one.
        if abs(a_side) >= abs(a_long):
            scale = got_side / a_side
        else:
            scale = got_long / a_long
        if scale < 0.995:
            mu_total = scale * total / (k.SLIDE_FACTOR * G)
            self._add(surface, mu_total, b, v_long0, "slide", w)
        else:
            # Not saturated: proves mu*G*df >= total.
            df = max(k.GRIP_FLOOR, 1 + k.DOWNFORCE * v_long0 * v_long0)
            tg = P.tyre_grip(k, b.get("distance", 0.0))
            lb = total / (G * tg * df)
            if surface == P.SURFACE_KERB:
                lb /= k.KERB_GRIP
                surface = 0
            # As a bound on the dry mu0 (the smallest rain loss gives the weakest bound).
            lb /= 1 - self.f * LOSS[surface][0] * w
            # Only move in steps of 0.01: each change rebuilds the speed envelope.
            if lb > self.lower[surface] + 0.01 and not self.samples[surface]:
                self.lower[surface] = min(lb, HIGH[surface])
                self.version += 1
