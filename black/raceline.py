"""Racing line: lateral offset e[i] from centerline point i along its normal (left = +).

1. Minimum curvature (coarse-to-fine projected Gauss-Seidel on sum |P[i-1] - 2P[i] + P[i+1]|^2)
   inside the track limits minus a margin.
2. Lap-time refinement: smooth local bumps of the offset, kept when the speed-profile lap time
   drops. Kerbs may be used (at kerb grip) where the generator put one on the inside.
"""

import math
import time

import physics as P


class RaceLine:
    def __init__(self, track, k, margin=1.0, kerb_margin=0.6):
        self.track = track
        self.k = k
        n = track.n
        self.n = n
        xs, ys = track.xs, track.ys
        self.cx = list(xs)
        self.cy = list(ys)
        # Unit left normal at each point (from the central-difference tangent).
        self.nx = [0.0] * n
        self.ny = [0.0] * n
        for i in range(n):
            tx, ty = track.tangent(i)
            self.nx[i] = -ty
            self.ny[i] = tx
        # Allowed offsets. Asphalt (or gravel) edge minus margin; kerbs extend the inside of a corner.
        kw = k.KERB_WIDTH
        self.lo = [0.0] * n
        self.hi = [0.0] * n
        self.lo_kerb = [0.0] * n
        self.hi_kerb = [0.0] * n
        kerbs = track.kerbs
        for i in range(n):
            half = track.ws[i] / 2
            self.hi[i] = half - margin
            self.lo[i] = -(half - margin)
            left = kerbs[(i - 1) % n] == P.KERB_LEFT and kerbs[i] == P.KERB_LEFT
            right = kerbs[(i - 1) % n] == P.KERB_RIGHT and kerbs[i] == P.KERB_RIGHT
            self.hi_kerb[i] = half + kw - kerb_margin if left else self.hi[i]
            self.lo_kerb[i] = -(half + kw - kerb_margin) if right else self.lo[i]
        self.e = [0.0] * n
        self.best_time = None
        self.listener = None  # called with (c, w) after any local change of e
        self.half = [track.ws[i] / 2 for i in range(n)]
        self.update_geometry()

    # ------------------------------------------------------------------ geometry
    def update_geometry(self):
        n = self.n
        e = self.e
        self.px = [self.cx[i] + e[i] * self.nx[i] for i in range(n)]
        self.py = [self.cy[i] + e[i] * self.ny[i] for i in range(n)]
        self._geom_from_points()

    def _geom_from_points(self):
        n = self.n
        px, py = self.px, self.py
        self.ds = [0.0] * n
        self.arc = [0.0] * n
        acc = 0.0
        for i in range(n):
            j = (i + 1) % n
            d = math.hypot(px[j] - px[i], py[j] - py[i])
            self.ds[i] = d
            self.arc[i] = acc
            acc += d
        self.length = acc
        self.curv = [curvature3(px, py, i, n) for i in range(n)]
        # Segment tangents.
        self.tx = [(px[(i + 1) % n] - px[i]) / max(self.ds[i], 1e-9) for i in range(n)]
        self.ty = [(py[(i + 1) % n] - py[i]) / max(self.ds[i], 1e-9) for i in range(n)]

    WIDTHS = (4, 6, 9, 13, 18)
    AMPS = (0.3, 0.7, 1.5, 3.0)

    def random_bump(self, rng, c):
        w = rng.choice(self.WIDTHS)
        amp = rng.choice(self.AMPS) * (1 if rng.random() < 0.5 else -1)
        return c, w, amp, rng.random() < 0.3

    def apply_bump(self, c, w, amp, use_kerb):
        """Adds a cosine bump to e around c (clamped to the limits). Returns the old values."""
        n = self.n
        old = {}
        for d in range(-w, w + 1):
            i = (c + d) % n
            f = 0.5 * (1 + math.cos(math.pi * d / (w + 1)))
            lo = self.lo_kerb[i] if use_kerb else self.lo[i]
            hi = self.hi_kerb[i] if use_kerb else self.hi[i]
            old[i] = self.e[i]
            v = self.e[i] + amp * f
            self.e[i] = min(hi, max(lo, v))
        self.update_local(c, w)
        return old

    def undo_bump(self, old, c, w):
        for i, v in old.items():
            self.e[i] = v
        self.update_local(c, w)

    def update_arc(self):
        acc = 0.0
        arc, ds = self.arc, self.ds
        for i in range(self.n):
            arc[i] = acc
            acc += ds[i]
        self.length = acc

    def update_local(self, c, w):
        """Geometry after changing e[c-w..c+w]: points, then ds/curvature/tangents around them.
        (arc is only refreshed by update_geometry; lap times only need ds and curv.)"""
        n = self.n
        e = self.e
        if self.listener is not None:
            self.listener(c, w)
        for d in range(-w, w + 1):
            i = (c + d) % n
            self.px[i] = self.cx[i] + e[i] * self.nx[i]
            self.py[i] = self.cy[i] + e[i] * self.ny[i]
        px, py = self.px, self.py
        for d in range(-w - 2, w + 2):
            i = (c + d) % n
            jn = (i + 1) % n
            dd = math.hypot(px[jn] - px[i], py[jn] - py[i])
            self.ds[i] = dd
            self.tx[i] = (px[jn] - px[i]) / max(dd, 1e-9)
            self.ty[i] = (py[jn] - py[i]) / max(dd, 1e-9)
            self.curv[i] = curvature3(px, py, i, n)

    def on_kerb(self, i):
        return self.e[i] > self.half[i] or self.e[i] < -self.half[i]

    # ------------------------------------------------------------------ min curvature
    def min_curvature(self, deadline, coarse_step=4, coarse_sweeps=300, fine_sweeps=80):
        """Projected Gauss-Seidel on the second differences, first on every coarse_step-th point."""
        n = self.n
        idx = list(range(0, n, coarse_step))
        if len(idx) >= 12 and n % coarse_step == 0:
            self._gauss_seidel(idx, coarse_sweeps, deadline)
            # Linear interpolation to the fine points.
            m = len(idx)
            for a in range(m):
                i0 = idx[a]
                i1 = idx[(a + 1) % m]
                e0, e1 = self.e[i0], self.e[i1]
                for q in range(1, coarse_step):
                    i = i0 + q
                    v = e0 + (e1 - e0) * q / coarse_step
                    self.e[i] = min(self.hi[i], max(self.lo[i], v))
        else:
            self._gauss_seidel(list(range(n)), coarse_sweeps, deadline)
        self._gauss_seidel(list(range(n)), fine_sweeps, deadline)
        self.update_geometry()

    def _gauss_seidel(self, idx, sweeps, deadline, omega=1.6):
        m = len(idx)
        cx, cy, nx, ny = self.cx, self.cy, self.nx, self.ny
        e, lo, hi = self.e, self.lo, self.hi
        px = [cx[i] + e[i] * nx[i] for i in idx]
        py = [cy[i] + e[i] * ny[i] for i in idx]
        for sweep in range(sweeps):
            if sweep % 10 == 0 and time.perf_counter() > deadline:
                break
            for a in range(m):
                i = idx[a]
                b1 = (a - 1) % m
                b2 = (a - 2) % m
                c1 = (a + 1) % m
                c2 = (a + 2) % m
                # Optimal e_i for the three second differences that contain P_i.
                sx = 4 * (px[b1] + px[c1]) - (px[b2] + px[c2]) - 6 * cx[i]
                sy = 4 * (py[b1] + py[c1]) - (py[b2] + py[c2]) - 6 * cy[i]
                target = (sx * nx[i] + sy * ny[i]) / 6.0
                v = e[i] + omega * (target - e[i])
                if v > hi[i]:
                    v = hi[i]
                elif v < lo[i]:
                    v = lo[i]
                e[i] = v
                px[a] = cx[i] + v * nx[i]
                py[a] = cy[i] + v * ny[i]

    # ------------------------------------------------------------------ lap-time refinement
    def project(self, x, y, seg_hint):
        """Closest point on the line polyline near centerline segment seg_hint.
        Returns (j, t, s, lateral offset (left +), distance)."""
        n = self.n
        px, py = self.px, self.py
        best = math.inf
        bj, bt = seg_hint, 0.0
        for d in range(-4, 5):
            j = (seg_hint + d) % n
            jj = (j + 1) % n
            dx = px[jj] - px[j]
            dy = py[jj] - py[j]
            l2 = dx * dx + dy * dy
            if l2 <= 0:
                continue
            t = ((x - px[j]) * dx + (y - py[j]) * dy) / l2
            t = 0.0 if t < 0 else 1.0 if t > 1 else t
            qx = px[j] + dx * t - x
            qy = py[j] + dy * t - y
            d2 = qx * qx + qy * qy
            if d2 < best:
                best, bj, bt = d2, j, t
        jj = (bj + 1) % n
        dx = px[jj] - px[bj]
        dy = py[jj] - py[bj]
        cross = dx * (y - py[bj]) - dy * (x - px[bj])
        dist = math.sqrt(best)
        lat = dist if cross >= 0 else -dist
        return bj, bt, self.arc[bj] + bt * self.ds[bj], lat, dist

    def index_at(self, s):
        """Line point index and fraction for arc position s (wrapped)."""
        import bisect
        s %= self.length
        j = bisect.bisect_right(self.arc, s) - 1
        if j < 0:
            j = 0
        return j, (s - self.arc[j]) / self.ds[j] if self.ds[j] > 0 else 0.0


def curvature3(px, py, i, n):
    """Signed curvature of the circle through points i-1, i, i+1 (left turn positive)."""
    ax, ay = px[(i - 1) % n], py[(i - 1) % n]
    bx, by = px[i], py[i]
    cx, cy = px[(i + 1) % n], py[(i + 1) % n]
    ab = math.hypot(bx - ax, by - ay)
    bc = math.hypot(cx - bx, cy - by)
    ca = math.hypot(ax - cx, ay - cy)
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    den = ab * bc * ca
    return 0.0 if den < 1e-12 else 2 * cross / den
