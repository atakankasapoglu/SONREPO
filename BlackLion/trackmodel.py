"""Track model on top of physics.Track: arc length, curvature, lookups by arc position."""

import bisect
import math


class TrackModel:
    def __init__(self, track):
        self.t = track
        n = track.n
        self.n = n
        self.length = track.length
        self.arc = track.arc  # arc[i] = distance along the centerline at point i
        # Signed curvature at each point from the circle through i-2, i, i+2 (like the
        # generator's cornerRadii), positive = turning left.
        xs, ys = track.xs, track.ys
        self.curv = [0.0] * n
        for i in range(n):
            ax, ay = xs[(i - 2) % n], ys[(i - 2) % n]
            bx, by = xs[i], ys[i]
            cx, cy = xs[(i + 2) % n], ys[(i + 2) % n]
            ab = math.hypot(bx - ax, by - ay)
            bc = math.hypot(cx - bx, cy - by)
            ca = math.hypot(ax - cx, ay - cy)
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            self.curv[i] = 0.0 if abs(cross) < 1e-12 else 2 * cross / (ab * bc * ca)
        # Unit tangent and left normal of each segment.
        self.tx = [track.seg_dx[i] / track.seg_len[i] for i in range(n)]
        self.ty = [track.seg_dy[i] / track.seg_len[i] for i in range(n)]
        self.cp_index = list(track.checkpoints)

    def s_of(self, seg, t):
        return self.arc[seg] + t * self.t.seg_len[seg]

    def wrap_s(self, s):
        return s % self.length

    def seg_at(self, s):
        """Segment index containing arc position s (wrapped) and the fraction along it."""
        s = s % self.length
        i = bisect.bisect_right(self.arc, s) - 1
        if i < 0:
            i = 0
        ln = self.t.seg_len[i]
        return i, (s - self.arc[i]) / ln if ln > 0 else 0.0

    def point_at(self, s, offset=0.0):
        """Centerline point at arc s, moved `offset` metres to the left."""
        i, f = self.seg_at(s)
        x = self.t.xs[i] + self.t.seg_dx[i] * f
        y = self.t.ys[i] + self.t.seg_dy[i] * f
        return x - self.ty[i] * offset, y + self.tx[i] * offset

    def ahead(self, s_from, s_to):
        """Forward distance from s_from to s_to along the loop, 0..length."""
        return (s_to - s_from) % self.length
