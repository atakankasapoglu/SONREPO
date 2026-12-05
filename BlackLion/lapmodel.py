"""Incremental lap-time model of a race line, for line refinement.

Same physics as speedprofile.envelope plus a forward (acceleration) pass (tyre = cs = bs = power = 1), but kept as
state: corner limits, braking envelope, forward speeds and the time of every segment. After a
local change of the line only the part that really changes is recomputed: the braking envelope
backwards from the change until it meets the old values again, the forward speeds from there
on until they meet the old values again. Every change is logged so it can be undone.

The envelope and the forward speeds are kept as circular fixed points
(env[i] = min(vc[i], brake(env[i+1])), v[i+1] = min(env[i+1], accel(v[i]))).
"""

import math

from speedprofile import corner_speed


class LapModel:
    def __init__(self, line, mus, rolls, k, vcap):
        self.line = line
        self.mus = mus      # per-point grip, kept up to date by the owner
        self.rl = rolls     # per-point rolling resistance
        self.k = k
        self.vcap = vcap
        self.log = []
        self.saved_total = 0.0
        self.full()

    # ------------------------------------------------------------------ helpers
    def _vc(self, i):
        curv = self.line.curv
        n = self.line.n
        a, b, c = abs(curv[i - 1]), abs(curv[i]), abs(curv[(i + 1) % n])
        kk = a if a > b else b
        if c > kk:
            kk = c
        return corner_speed(self.mus[i] * self.k.G, kk, self.k, 1.0, self.vcap)

    def _brake(self, i, vj):
        """Fastest v_i that can still brake to vj at the next point."""
        k = self.k
        line = self.line
        n = line.n
        j = (i + 1) % n
        mus = self.mus
        mu_ij = (mus[i] if mus[i] < mus[j] else mus[j]) * k.G
        ki, kj = abs(line.curv[i]), abs(line.curv[j])
        vj2 = vj * vj
        df = 1 + k.DOWNFORCE * vj2
        if df < k.GRIP_FLOOR:
            df = k.GRIP_FLOOR
        mg = mu_ij * df
        extra = k.DRAG * vj2 + self.rl[i] * vj + 0.5 * kj * kj * vj2 * vj * k.DT
        lj = vj2 * kj
        dsi = line.ds[i]
        vi2 = vj2
        for _r in range(2):
            lat = vi2 * ki
            if lj > lat:
                lat = lj
            a = math.sqrt(mg * mg - lat * lat) if lat < mg else 0.0
            if a > k.BRAKE_ACCEL:
                a = k.BRAKE_ACCEL
            vi2 = vj2 + 2 * (a + extra) * dsi
        return math.sqrt(vi2)

    def _accel(self, i, cur):
        """Speed at the next point when accelerating as hard as possible from cur at i."""
        k = self.k
        line = self.line
        vv = cur if cur > 1.0 else 1.0
        rev = k.REV_LIMIT_SPEED
        if cur < rev:
            ep = k.ENGINE_POWER / vv
            push = k.ENGINE_ACCEL if k.ENGINE_ACCEL < ep else ep
        else:
            push = 0.0
        df = 1 + k.DOWNFORCE * cur * cur
        if df < k.GRIP_FLOOR:
            df = k.GRIP_FLOOR
        mg = self.mus[i] * k.G * df
        kk = abs(line.curv[i])
        lat = cur * cur * kk
        room = math.sqrt(mg * mg - lat * lat) if lat < mg else 0.0
        if push > room:
            push = room
        a = push - k.DRAG * cur * cur - self.rl[i] * cur - 0.5 * kk * kk * cur * cur * cur * k.DT
        nv2 = cur * cur + 2 * a * line.ds[i]
        nv = math.sqrt(nv2) if nv2 > 0 else 0.5
        if nv > rev and cur <= rev:
            nv = rev if rev > cur else cur
        return nv

    # ------------------------------------------------------------------ full computation
    def full(self):
        line = self.line
        n = line.n
        self.vc = [self._vc(i) for i in range(n)]
        env = list(self.vc)
        for _ in range(4):
            changed = False
            for i in range(n - 1, -1, -1):
                b = self._brake(i, env[(i + 1) % n])
                if b < env[i]:
                    env[i] = b
                    changed = True
            if not changed:
                break
        self.env = env
        start = min(range(n), key=env.__getitem__)
        v = [0.0] * n
        v[start] = env[start]
        for q in range(2 * n):
            i = (start + q) % n
            j = (i + 1) % n
            nv = self._accel(i, v[i])
            if nv > env[j]:
                nv = env[j]
            if q >= n and nv == v[j]:
                break
            v[j] = nv
        self.v = v
        ds = line.ds
        self.tt = [2 * ds[i] / (v[i] + v[(i + 1) % n]) if v[i] + v[(i + 1) % n] > 1e-6 else 1.0
                   for i in range(n)]
        self.total = math.fsum(self.tt)
        self.log = []
        return self.total

    # ------------------------------------------------------------------ incremental update
    def update_steps(self, c, w, chunk=0):
        """After e[c-w..c+w] changed (and mus/rolls there): recompute what changes. Generator
        (yields every `chunk` points if chunk > 0); returns the new total. The changes are logged
        until commit() or undo()."""
        line = self.line
        n = line.n
        log = self.log = []
        self.saved_total = self.total
        vc, env, v, tt = self.vc, self.env, self.v, self.tt
        lo, hi = c - w - 2, c + w + 2
        for i in range(lo, hi + 1):
            ii = i % n
            nv = self._vc(ii)
            if nv != vc[ii]:
                log.append((vc, ii, vc[ii]))
                vc[ii] = nv
        # Backward: braking envelope.
        i = hi
        steps = 0
        while steps <= n:
            ii = i % n
            b = self._brake(ii, env[(ii + 1) % n])
            nv = vc[ii] if vc[ii] < b else b
            if nv == env[ii]:
                if i < lo:
                    break
            else:
                log.append((env, ii, env[ii]))
                env[ii] = nv
            i -= 1
            steps += 1
            if chunk and steps % chunk == 0:
                yield
        # Forward: speeds and segment times, from the point before the first possible change.
        i = i - 1 if i < lo else lo - 1
        ds = line.ds
        total = self.total
        steps = 0
        while steps <= 2 * n:
            ii = i % n
            jj = (ii + 1) % n
            nv = self._accel(ii, v[ii])
            if nv > env[jj]:
                nv = env[jj]
            s = v[ii] + nv
            t = 2 * ds[ii] / s if s > 1e-6 else 1.0
            if t != tt[ii]:
                log.append((tt, ii, tt[ii]))
                total += t - tt[ii]
                tt[ii] = t
            if nv == v[jj]:
                if i + 1 > hi:
                    break
            else:
                log.append((v, jj, v[jj]))
                v[jj] = nv
            i += 1
            steps += 1
            if chunk and steps % chunk == 0:
                yield
        self.total = total
        return total

    def update(self, c, w):
        it = self.update_steps(c, w)
        try:
            while True:
                next(it)
        except StopIteration as e:
            return e.value

    def commit(self):
        self.log = []

    def undo(self):
        for arr, i, old in reversed(self.log):
            arr[i] = old
        self.log = []
        self.total = self.saved_total
