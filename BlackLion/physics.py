"""Exact copy of the engine physics (engine/src/physics.ts, track.ts, race.ts, setup.ts).

Same order of operations, same clamps, same tie rules, so a simulated tick matches the engine
to the last few bits (only cos/sin/atan2 may differ in the last digit between JS and C libm).
tools/test_physics.py checks this against engine/vectors/physics.json and kerb vectors.

Values the engine does not send in init.constants (GRIP_FLOOR, ROLL) are taken from
init.constants if a future version sends them, else from RULES.md.
"""

import math

SURFACE_ASPHALT, SURFACE_GRAVEL, SURFACE_GRASS, SURFACE_KERB = 0, 1, 2, 3
KERB_NONE, KERB_LEFT, KERB_RIGHT = 0, 1, 2

# Not sent in init.constants (engine v0.3); RULES.md section 3.
DEFAULT_ROLL = (0.01, 0.05, 0.6, 0.03)
DEFAULT_GRIP_FLOOR = 0.5

# Base constants (RULES.md). Only used for keys missing from init.constants.
BASE_CONSTANTS = {
    "DT": 0.05, "G": 9.81, "ENGINE_ACCEL": 9.0, "ENGINE_POWER": 225.0, "BRAKE_ACCEL": 14.0,
    "REVERSE_ACCEL": 3.0, "YAW_MAX": 2.0, "YAW_FULL_SPEED": 8.0, "YAW_GRIP": 1.1, "DRAG": 0.0008,
    "SLIDE_FACTOR": 0.8, "VERGE": 6.0, "CAR_RADIUS": 1.5, "WALL_BOUNCE": 0.3, "WALL_FRICTION": 0.5,
    "CAR_RESTITUTION": 0.5, "KERB_WIDTH": 2.0, "KERB_GRIP": 0.85, "BOOST_ACCEL": 6.0,
    "BOOST_POWER": 250.0, "BOOST_DRAIN": 0.25, "BOOST_REGEN": 0.005, "START_ENERGY": 0.5,
    "DAMAGE_THRESHOLD": 3.0, "WALL_DAMAGE": 0.012, "CAR_DAMAGE": 0.012, "DAMAGE_POWER_LOSS": 0.5,
    "STALL_TICKS": 600, "FINISH_GRACE_TICKS": 600, "MASS": 740.0, "DOWNFORCE": 0.0,
    "REV_LIMIT_SPEED": 75.0, "BOOST_SYSTEM": 0, "OVERBOOST_SHARE": 0.0, "OVERBOOST_TICKS": 0,
    "OVERBOOST_RECHARGE_TICKS": 0, "TYRE_GRIP": 1.0, "TYRE_LIFE": 8000.0, "TYRE_WEAR": 0.03,
    "TYRE_CLIFF": 0.2, "TYRE_CLIFF_LENGTH": 800.0, "REF_MASS": 740.0,
}

PI = math.pi
TWO_PI = 2 * math.pi


class Consts:
    """A car's constants. Unknown keys are kept as attributes too (harmless)."""

    def __init__(self, raw=None):
        merged = dict(BASE_CONSTANTS)
        if isinstance(raw, dict):
            for key, val in raw.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    merged[key] = val
        for key, val in merged.items():
            if isinstance(key, str) and key.isidentifier():
                setattr(self, key, val)
        roll = raw.get("ROLL") if isinstance(raw, dict) else None
        self.ROLL = tuple(roll) if isinstance(roll, (list, tuple)) and len(roll) >= 4 else DEFAULT_ROLL
        self.GRIP_FLOOR = merged.get("GRIP_FLOOR", DEFAULT_GRIP_FLOOR)
        self.overboost = self.BOOST_SYSTEM == 1


def tyre_grip(k, distance):
    used = min(distance, k.TYRE_LIFE) / k.TYRE_LIFE
    g = k.TYRE_GRIP * (1 - k.TYRE_WEAR * used)
    if distance > k.TYRE_LIFE:
        g *= 1 - k.TYRE_CLIFF * min(1, (distance - k.TYRE_LIFE) / k.TYRE_CLIFF_LENGTH)
    return g


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def wrap_angle(a):
    while a > PI:
        a -= TWO_PI
    while a <= -PI:
        a += TWO_PI
    return a


def sign(v):
    return 1.0 if v > 0 else -1.0 if v < 0 else v * 0.0  # sign(0) = 0 (keeps -0 like JS)


class Projection:
    __slots__ = ("seg", "t", "px", "py", "dist", "nx", "ny", "width", "side")


class Track:
    """Track geometry, exactly like engine/src/track.ts, with a grid index for project()."""

    CELL = 10.0

    def __init__(self, data, kerb_width=2.0):
        pts = data["points"]
        n = len(pts)
        self.n = n
        self.verge = float(data.get("verge", 6.0))
        self.kerb_width = kerb_width
        self.checkpoints = list(data["checkpoints"])
        self.xs = [float(p[0]) for p in pts]
        self.ys = [float(p[1]) for p in pts]
        self.ws = [float(p[2]) for p in pts]
        self.surfaces = [int(p[3]) for p in pts]
        self.kerbs = [int(p[4]) for p in pts]
        self.seg_dx = [0.0] * n
        self.seg_dy = [0.0] * n
        self.seg_len2 = [0.0] * n
        self.seg_len = [0.0] * n
        self.arc = [0.0] * n
        acc = 0.0
        for i in range(n):
            j = (i + 1) % n
            dx = self.xs[j] - self.xs[i]
            dy = self.ys[j] - self.ys[i]
            self.seg_dx[i] = dx
            self.seg_dy[i] = dy
            self.seg_len2[i] = dx * dx + dy * dy
            self.seg_len[i] = math.sqrt(dx * dx + dy * dy)
            self.arc[i] = acc
            acc += math.sqrt(dx * dx + dy * dy)
        self.length = acc
        self._build_grid()

    # ---- spatial index -------------------------------------------------------------
    def _build_grid(self):
        c = self.CELL
        self.grid = {}
        for i in range(self.n):
            x0, y0 = self.xs[i], self.ys[i]
            x1, y1 = x0 + self.seg_dx[i], y0 + self.seg_dy[i]
            for gx in range(int(math.floor(min(x0, x1) / c)), int(math.floor(max(x0, x1) / c)) + 1):
                for gy in range(int(math.floor(min(y0, y1) / c)), int(math.floor(max(y0, y1) / c)) + 1):
                    self.grid.setdefault((gx, gy), []).append(i)
        # Largest search ring that can matter: wall distance plus a cell.
        self.max_ring = int(max(self.ws) / 2 + self.verge + 60) // int(c) + 2

    def nearest(self, x, y):
        """(seg, t, d2) of the closest centerline point: same result as the engine's full scan,
        including its tie rule (lowest segment index wins)."""
        c = self.CELL
        gx = int(math.floor(x / c))
        gy = int(math.floor(y / c))
        xs, ys, sdx, sdy, sl2, grid = self.xs, self.ys, self.seg_dx, self.seg_dy, self.seg_len2, self.grid
        best = math.inf
        best_seg = -1
        best_t = 0.0
        r = 0
        scanned = 0
        while True:
            # Cells on the ring at Chebyshev distance r.
            for cx in range(gx - r, gx + r + 1):
                edge = cx == gx - r or cx == gx + r
                for cy in (range(gy - r, gy + r + 1) if edge else (gy - r, gy + r)):
                    lst = grid.get((cx, cy))
                    if not lst:
                        continue
                    for i in lst:
                        ax = xs[i]
                        ay = ys[i]
                        dx = sdx[i]
                        dy = sdy[i]
                        t = ((x - ax) * dx + (y - ay) * dy) / sl2[i]
                        if t < 0:
                            t = 0.0
                        elif t > 1:
                            t = 1.0
                        qx = ax + dx * t - x
                        qy = ay + dy * t - y
                        d2 = qx * qx + qy * qy
                        if d2 < best or (d2 == best and i < best_seg):
                            best = d2
                            best_seg = i
                            best_t = t
            scanned = r
            # Every point within r*c of (x, y) lies in a scanned cell.
            if best_seg >= 0 and best < (scanned * c) * (scanned * c) * (1 - 1e-12):
                break
            r += 1
            if r > self.max_ring:
                return self._nearest_full(x, y)
        return best_seg, best_t, best

    def _nearest_full(self, x, y):
        best = math.inf
        best_seg = 0
        best_t = 0.0
        xs, ys, sdx, sdy, sl2 = self.xs, self.ys, self.seg_dx, self.seg_dy, self.seg_len2
        for i in range(self.n):
            ax = xs[i]
            ay = ys[i]
            dx = sdx[i]
            dy = sdy[i]
            t = ((x - ax) * dx + (y - ay) * dy) / sl2[i]
            if t < 0:
                t = 0.0
            elif t > 1:
                t = 1.0
            qx = ax + dx * t - x
            qy = ay + dy * t - y
            d2 = qx * qx + qy * qy
            if d2 < best:
                best = d2
                best_seg = i
                best_t = t
        return best_seg, best_t, best

    def nearest_hint(self, x, y, hint, window=4):
        """Like nearest(), scanning only segments hint-window..hint+window. Within the wall
        distance the closest point moves continuously (corners are wider than the track and
        separate parts are far apart), so a small move never jumps out of the window; if the
        minimum sits on the window's edge we fall back to the full search. Same tie rule."""
        n = self.n
        xs, ys, sdx, sdy, sl2 = self.xs, self.ys, self.seg_dx, self.seg_dy, self.seg_len2
        best = math.inf
        best_seg = -1
        best_t = 0.0
        best_k = 0
        for kk in range(-window, window + 1):
            i = (hint + kk) % n
            ax = xs[i]
            ay = ys[i]
            dx = sdx[i]
            dy = sdy[i]
            t = ((x - ax) * dx + (y - ay) * dy) / sl2[i]
            if t < 0:
                t = 0.0
            elif t > 1:
                t = 1.0
            qx = ax + dx * t - x
            qy = ay + dy * t - y
            d2 = qx * qx + qy * qy
            if d2 < best or (d2 == best and i < best_seg):
                best = d2
                best_seg = i
                best_t = t
                best_k = kk
        if best_k <= -window + 1 or best_k >= window - 1 or n <= 2 * window + 1:
            return self.nearest(x, y)
        return best_seg, best_t, best

    def project(self, x, y, hint=-1):
        seg, t, best = self.nearest(x, y) if hint < 0 else self.nearest_hint(x, y, hint)
        p = Projection()
        px = self.xs[seg] + self.seg_dx[seg] * t
        py = self.ys[seg] + self.seg_dy[seg] * t
        dist = math.sqrt(best)
        if dist > 1e-9:
            nx = (x - px) / dist
            ny = (y - py) / dist
        else:
            ln = math.sqrt(self.seg_len2[seg])
            nx = -self.seg_dy[seg] / ln
            ny = self.seg_dx[seg] / ln
        j = (seg + 1) % self.n
        width = self.ws[seg] + (self.ws[j] - self.ws[seg]) * t
        cross = self.seg_dx[seg] * (y - py) - self.seg_dy[seg] * (x - px)
        p.seg, p.t, p.px, p.py, p.dist, p.nx, p.ny, p.width = seg, t, px, py, dist, nx, ny, width
        p.side = 1 if cross >= 0 else -1
        return p

    def surface_at(self, p):
        half = p.width / 2
        if p.dist <= half:
            return self.surfaces[p.seg]
        if p.dist <= half + self.kerb_width:
            kerb = self.kerbs[p.seg]
            if (kerb == KERB_LEFT and p.side > 0) or (kerb == KERB_RIGHT and p.side < 0):
                return SURFACE_KERB
        return SURFACE_GRASS

    def wall_distance(self, p):
        return p.width / 2 + self.verge

    def tangent(self, i):
        n = self.n
        a = (i - 1 + n) % n
        b = (i + 1) % n
        dx = self.xs[b] - self.xs[a]
        dy = self.ys[b] - self.ys[a]
        ln = math.sqrt(dx * dx + dy * dy)
        return dx / ln, dy / ln

    def cross_checkpoint(self, k, x0, y0, x1, y1):
        """Fraction 0..1 of the move at which it crosses checkpoint k forwards, else -1."""
        i = self.checkpoints[k]
        cx, cy = self.xs[i], self.ys[i]
        tx, ty = self.tangent(i)
        s0 = (x0 - cx) * tx + (y0 - cy) * ty
        s1 = (x1 - cx) * tx + (y1 - cy) * ty
        if not (s0 < 0 and s1 >= 0):
            return -1.0
        f = s0 / (s0 - s1)
        ix = x0 + (x1 - x0) * f
        iy = y0 + (y1 - y0) * f
        lateral = abs((ix - cx) * -ty + (iy - cy) * tx)
        if lateral > self.ws[i] / 2 + self.verge:
            return -1.0
        return f


class Car:
    __slots__ = ("x", "y", "heading", "vx", "vy", "energy", "damage", "distance",
                 "ob_ticks", "ob_cool", "k", "boosted")

    def __init__(self, k, x=0.0, y=0.0, heading=0.0, vx=0.0, vy=0.0, energy=0.0, damage=0.0,
                 distance=0.0, ob_ticks=0, ob_cool=0):
        self.k = k
        self.x, self.y, self.heading, self.vx, self.vy = x, y, heading, vx, vy
        self.energy, self.damage, self.distance = energy, damage, distance
        self.ob_ticks, self.ob_cool = ob_ticks, ob_cool
        self.boosted = False

    def copy(self):
        c = Car(self.k, self.x, self.y, self.heading, self.vx, self.vy, self.energy, self.damage,
                self.distance, self.ob_ticks, self.ob_cool)
        return c


def grip_of(surface, mu, kerb_grip):
    """mu = [asphalt, gravel, grass]. Kerbs get a share of the asphalt grip."""
    return mu[SURFACE_ASPHALT] * kerb_grip if surface == SURFACE_KERB else mu[surface]


def move_car(car, throttle, steer, boost, track, mu, surface=None):
    """Steps 1-10. Mutates car. Returns the surface used. `surface` may be passed if known."""
    k = car.k
    DT = k.DT
    G = k.G
    overboost = k.overboost

    # 1. Clamp inputs. NaN counts as 0.
    throttle = clamp(throttle if finite(throttle) else 0.0, -1.0, 1.0)
    steer = clamp(steer if finite(steer) else 0.0, -1.0, 1.0)
    boost = clamp(boost if finite(boost) else 0.0, 0.0, 1.0)
    if throttle <= 0 or car.energy <= 0:
        boost = 0.0
    if overboost:
        if boost > 0 and not car.ob_ticks and not car.ob_cool:
            car.ob_ticks = k.OVERBOOST_TICKS
        boost = 0.0
    pushing = overboost and car.ob_ticks > 0

    # 2. Surface under the car.
    if surface is None:
        surface = track.surface_at(track.project(car.x, car.y))
    roll = k.ROLL[surface]

    # 3. Steer.
    h = car.heading
    fx = math.cos(h)
    fy = math.sin(h)
    v_long = car.vx * fx + car.vy * fy
    m = grip_of(surface, mu, k.KERB_GRIP) * tyre_grip(k, car.distance) * \
        max(k.GRIP_FLOOR, 1 + k.DOWNFORCE * v_long * v_long)
    turn_scale = min(1.0, abs(v_long) / k.YAW_FULL_SPEED)
    grip_yaw = (k.YAW_GRIP * m * G) / max(abs(v_long), 1.0)
    yaw = clamp(steer * k.YAW_MAX * turn_scale, -grip_yaw, grip_yaw)
    car.heading = wrap_angle(h + yaw * sign(v_long) * DT)
    fx = math.cos(car.heading)
    fy = math.sin(car.heading)
    nx = -fy
    ny = fx

    # 4. Split velocity.
    v_long = car.vx * fx + car.vy * fy
    v_side = car.vx * nx + car.vy * ny

    # 5. Demand.
    braking = throttle < 0 and v_long > 0.5
    power = 1 - k.DAMAGE_POWER_LOSS * car.damage
    v = max(abs(v_long), 1.0)
    revs = 1 if v_long < k.REV_LIMIT_SPEED else 0
    engine = min(k.ENGINE_ACCEL, k.ENGINE_POWER / v) * revs
    extra = min(k.BOOST_ACCEL, k.BOOST_POWER / v) * revs
    if pushing:
        extra = min(k.ENGINE_ACCEL, k.ENGINE_POWER / v) * k.OVERBOOST_SHARE * revs
        boost = 1.0 if throttle > 0 else 0.0
    car.boosted = boost > 0 and extra > 0
    if throttle >= 0:
        a_long = (throttle * engine + boost * extra) * power
    elif braking:
        a_long = throttle * k.BRAKE_ACCEL
    else:
        a_long = throttle * k.REVERSE_ACCEL
    a_side = -v_side / DT

    # 6. Friction circle.
    max_a = m * G
    total = math.sqrt(a_long * a_long + a_side * a_side)
    if total > max_a:
        scale = (max_a * k.SLIDE_FACTOR) / total
        a_long *= scale
        a_side *= scale

    # 7. Boost energy.
    if overboost:
        if car.ob_ticks:
            car.ob_ticks -= 1
            if car.ob_ticks == 0:
                car.ob_cool = k.OVERBOOST_RECHARGE_TICKS
            car.energy = car.ob_ticks / k.OVERBOOST_TICKS
        else:
            if car.ob_cool:
                car.ob_cool -= 1
            car.energy = 1 - car.ob_cool / k.OVERBOOST_RECHARGE_TICKS
    else:
        car.energy -= boost * k.BOOST_DRAIN * DT
        if braking:
            car.energy -= k.BOOST_REGEN * a_long * DT
        car.energy = clamp(car.energy, 0.0, 1.0)

    # 8. Apply.
    v_long += a_long * DT
    v_side += a_side * DT
    if braking and v_long < 0:
        v_long = 0.0
    car.vx = v_long * fx + v_side * nx
    car.vy = v_long * fy + v_side * ny

    # 9. Drag and rolling resistance.
    speed = math.sqrt(car.vx * car.vx + car.vy * car.vy)
    keep = max(0.0, 1 - (k.DRAG * speed + roll) * DT)
    car.vx *= keep
    car.vy *= keep

    # 10. Move.
    car.x += car.vx * DT
    car.y += car.vy * DT
    car.distance = car.distance + math.sqrt(car.vx * car.vx + car.vy * car.vy) * DT
    return surface


def add_damage(car, impact, per_ms):
    if impact <= car.k.DAMAGE_THRESHOLD:
        return
    car.damage = min(1.0, car.damage + per_ms * (impact - car.k.DAMAGE_THRESHOLD))


def apply_walls(car, track):
    """Step 11. Returns True if the car was on/over the wall."""
    p = track.project(car.x, car.y)
    limit = track.wall_distance(p)
    if p.dist <= limit:
        return False
    car.x = p.px + p.nx * limit
    car.y = p.py + p.ny * limit
    vn = car.vx * p.nx + car.vy * p.ny
    if vn > 0:
        add_damage(car, vn, car.k.WALL_DAMAGE)
        tx = car.vx - vn * p.nx
        ty = car.vy - vn * p.ny
        # The engine uses the base WALL_FRICTION / WALL_BOUNCE for every car.
        car.vx = tx * WALL_FRICTION - vn * WALL_BOUNCE * p.nx
        car.vy = ty * WALL_FRICTION - vn * WALL_BOUNCE * p.ny
    return True


WALL_FRICTION = BASE_CONSTANTS["WALL_FRICTION"]
WALL_BOUNCE = BASE_CONSTANTS["WALL_BOUNCE"]
CAR_RESTITUTION = BASE_CONSTANTS["CAR_RESTITUTION"]
CAR_RADIUS = BASE_CONSTANTS["CAR_RADIUS"]
REF_MASS = 740.0


def set_global_constants(k):
    """The engine's walls/collisions use the base table; take them from init if present."""
    global WALL_FRICTION, WALL_BOUNCE, CAR_RESTITUTION, CAR_RADIUS
    WALL_FRICTION = k.WALL_FRICTION
    WALL_BOUNCE = k.WALL_BOUNCE
    CAR_RESTITUTION = k.CAR_RESTITUTION
    CAR_RADIUS = k.CAR_RADIUS


def apply_collisions(cars):
    """Step 12, pairs in list order (the engine's order of car id)."""
    r2 = 2 * CAR_RADIUS
    n = len(cars)
    for i in range(n):
        for j in range(i + 1, n):
            a = cars[i]
            b = cars[j]
            dx = b.x - a.x
            dy = b.y - a.y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist >= r2:
                continue
            if dist > 1e-9:
                dx /= dist
                dy /= dist
            else:
                dx = 1.0
                dy = 0.0
            push = (r2 - dist) / 2
            a.x -= dx * push
            a.y -= dy * push
            b.x += dx * push
            b.y += dy * push
            rel = (b.vx - a.vx) * dx + (b.vy - a.vy) * dy
            if rel < 0:
                add_damage(a, -rel, a.k.CAR_DAMAGE)
                add_damage(b, -rel, b.k.CAR_DAMAGE)
                ma = a.k.MASS / REF_MASS
                mb = b.k.MASS / REF_MASS
                jj = -(1 + CAR_RESTITUTION) * rel
                ja = (jj * mb) / (ma + mb)
                jb = (jj * ma) / (ma + mb)
                a.vx -= ja * dx
                a.vy -= ja * dy
                b.vx += jb * dx
                b.vy += jb * dy


def step_race(cars, commands, track, mu, progress=None):
    """One engine tick for active cars (Race.step without coasting/DNF bookkeeping).
    progress: optional list of dicts with nextCheckpoint/lap per car, updated in place.
    Returns the list of surfaces after the step."""
    before = [(c.x, c.y) for c in cars]
    for c, cmd in zip(cars, commands):
        move_car(c, cmd[0], cmd[1], cmd[2] if len(cmd) > 2 else 0.0, track, mu)
        apply_walls(c, track)
    if len(cars) > 1:
        apply_collisions(cars)
        for c in cars:
            apply_walls(c, track)
    if progress is not None:
        ncp = len(track.checkpoints)
        for c, (x0, y0), pr in zip(cars, before, progress):
            f = track.cross_checkpoint(pr["nextCheckpoint"], x0, y0, c.x, c.y)
            if f >= 0:
                if pr["nextCheckpoint"] == 0:
                    pr["lap"] += 1
                pr["nextCheckpoint"] = (pr["nextCheckpoint"] + 1) % ncp
    return [track.surface_at(track.project(c.x, c.y)) for c in cars]


def step_solo(car, throttle, steer, boost, track, mu, surface, hint=-1):
    """One solo engine tick (move + walls) with one projection in the common case.
    Returns (surface after the step, wall impact speed or 0, projection after the step).
    Identical to move_car + apply_walls + surface_at for a car racing alone."""
    move_car(car, throttle, steer, boost, track, mu, surface)
    p = track.project(car.x, car.y, hint)
    limit = p.width / 2 + track.verge
    impact = 0.0
    if p.dist > limit:
        car.x = p.px + p.nx * limit
        car.y = p.py + p.ny * limit
        vn = car.vx * p.nx + car.vy * p.ny
        if vn > 0:
            impact = vn
            add_damage(car, vn, car.k.WALL_DAMAGE)
            tx = car.vx - vn * p.nx
            ty = car.vy - vn * p.ny
            car.vx = tx * WALL_FRICTION - vn * WALL_BOUNCE * p.nx
            car.vy = ty * WALL_FRICTION - vn * WALL_BOUNCE * p.ny
        p = track.project(car.x, car.y, p.seg)
    return track.surface_at(p), impact, p
