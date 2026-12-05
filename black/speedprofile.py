"""Speed profile along a line (lists indexed by line point).

Grip (engine steps 3 and 6): a car may use mu*G*max(GRIP_FLOOR, 1 + DOWNFORCE*v^2) in total,
mu = surface mu * tyre grip. Without sliding, a tick turning by delta needs a sideways
acceleration v*sin(delta)/DT ~ v^2*kappa, and loses v*(1-cos(delta)) of speed (~kappa^2 v^3 DT/2).

- corner limit:   v^2 |kappa| <= cs * grip(v)
- backward pass:  braking inside the friction circle (bs * what the corner leaves), plus drag
The controller targets the backward envelope. The forward pass (lap time) lives in lapmodel.py.
"""

import math


def corner_speed(mu_g, kappa, k, safety, vcap):
    """Largest v with v^2 |kappa| <= safety * mu_g * max(floor, 1 + D v^2)."""
    ak = abs(kappa)
    if ak < 1e-6:
        return vcap
    c = safety * mu_g / ak
    d = k.DOWNFORCE
    den = 1 - c * d
    v2 = c / den if den > 1e-6 else vcap * vcap
    if 1 + d * v2 < k.GRIP_FLOOR:
        v2 = c * k.GRIP_FLOOR
    return min(vcap, math.sqrt(max(v2, 0.0)))


def run(it):
    """Runs a step generator to the end and returns its result."""
    try:
        while True:
            next(it)
    except StopIteration as e:
        return e.value


def envelope(curv, ds, mus, k, tyre, cs, bs, vcap, roll=None):
    """Corner limits, then the backward (braking) pass twice round the loop. Returns list v."""
    return run(envelope_steps(curv, ds, mus, k, tyre, cs, bs, vcap, roll, 0))


def envelope_steps(curv, ds, mus, k, tyre, cs, bs, vcap, roll=None, chunk=0):
    """Generator version: yields every `chunk` points (0 = never), returns the envelope."""
    n = len(curv)
    g = k.G
    D = k.DOWNFORCE
    floor = k.GRIP_FLOOR
    drag = k.DRAG
    dt = k.DT
    brake_max = k.BRAKE_ACCEL
    rl = roll if roll is not None else [k.ROLL[0]] * n
    v = [0.0] * n
    for i in range(n):
        # The tightest of the neighbouring points: the car is between points most of the time.
        a, b, c = abs(curv[i - 1]), abs(curv[i]), abs(curv[i + 1 if i + 1 < n else 0])
        kk = a if a > b else b
        if c > kk:
            kk = c
        v[i] = corner_speed(mus[i] * tyre * g, kk, k, cs, vcap)
        if chunk and i % chunk == 0:
            yield
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            if chunk and i % chunk == 0:
                yield
            j = i + 1 if i + 1 < n else 0
            vj = v[j]
            vj2 = vj * vj
            mu_ij = (mus[i] if mus[i] < mus[j] else mus[j]) * tyre * g
            ki, kj = abs(curv[i]), abs(curv[j])
            # Braking from v_i down to v_j: the corner load is largest at the faster end, so
            # solve for v_i with the lateral load at v_i (two fixed-point rounds).
            vi2 = vj2
            for _r in range(2):
                df = 1 + D * vj2
                if df < floor:
                    df = floor
                mg = mu_ij * df
                lat = vi2 * ki
                lj = vj2 * kj
                if lj > lat:
                    lat = lj
                if lat < mg:
                    a = bs * math.sqrt(mg * mg - lat * lat)
                else:
                    a = 0.0
                if a > brake_max:
                    a = brake_max
                a += drag * vj2 + rl[i] * vj + 0.5 * kj * kj * vj2 * vj * dt
                vi2 = vj2 + 2 * a * ds[i]
            if vi2 < v[i] * v[i]:
                v[i] = math.sqrt(vi2)
    return v
