"""Line-tracking controller using the engine's own equations.

Lateral: in the space domain the car obeys de/ds = sin(psi), dpsi/ds = kappa_cmd - kappa_line,
so kappa_cmd = kappa_line - e/L^2 - 2*zeta*sin(psi)/L gives a critically damped return to the
line over ~L metres, at any speed. The heading for the next tick is then set so the velocity
turns by kappa_cmd*v*DT, never more than the grip can hold without sliding (step 6).

Longitudinal: the throttle is inverted from steps 5-9 so the speed after this tick matches the
target (turning loss, drag and roll included), within what the friction circle leaves.
"""

import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Controller:
    ZETA = 0.9
    PSI_MAX = 0.35  # largest course angle to the line the controller asks for

    def __init__(self, k):
        self.k = k

    def command(self, x, y, h, vx, vy, damage, line, j, t, lat, kappa_ff, v_target, mu_g,
                grip_use=0.985):
        """Returns (throttle, steer, a_side_used). mu_g: total grip (mu*tyre*df*G) now."""
        k = self.k
        DT = k.DT
        speed = math.hypot(vx, vy)
        c0, s0 = math.cos(h), math.sin(h)
        v_long0 = vx * c0 + vy * s0

        # Line direction at the projection, blended over the segment.
        n = line.n
        jn = (j + 1) % n
        th0 = math.atan2(line.ty[j], line.tx[j])
        th1 = math.atan2(line.ty[jn], line.tx[jn])
        theta = th0 + wrap(th1 - th0) * t
        course = math.atan2(vy, vx) if speed > 1.0 else h
        psi = wrap(course - theta)

        # Over the target speed: keep part of the grip for braking (otherwise a car at the
        # cornering limit can never slow down and drifts off).
        a_max_total = mu_g * grip_use
        over = v_long0 - v_target
        if over > 0.2:
            a_brake = min(over / DT, k.BRAKE_ACCEL, 0.6 * a_max_total)
            a_lat_max = math.sqrt(max(a_max_total * a_max_total - a_brake * a_brake, 0.0))
        else:
            a_lat_max = a_max_total

        L = max(6.0, 0.30 * speed)
        kappa_cmd = kappa_ff - lat / (L * L) - 2 * self.ZETA * math.sin(psi) / L
        # Desired heading after this tick: the velocity should turn by kappa_cmd * v * DT.
        want = course + kappa_cmd * max(speed, 0.5) * DT
        # Join the line at a shallow angle (slow starts would otherwise cut across sharply).
        lim = max(self.PSI_MAX, abs(psi))
        rel = wrap(want - theta)
        if rel > lim:
            want = theta + lim
        elif rel < -lim:
            want = theta - lim
        a_max = a_max_total
        if speed > 1.0:
            # No-slide band for the new heading: |v sin(course - h_new)| <= a_side_max * DT.
            beta_max = math.asin(min(1.0, a_lat_max * DT / speed))
            d = wrap(want - course)
            if d > beta_max:
                want = course + beta_max
            elif d < -beta_max:
                want = course - beta_max
        delta = wrap(want - h)
        turn_scale = min(1.0, abs(v_long0) / k.YAW_FULL_SPEED)
        sgn = 1.0 if v_long0 >= 0 else -1.0
        if turn_scale > 1e-3:
            steer = (delta / DT) * sgn / (k.YAW_MAX * turn_scale)
        else:
            steer = 1.0 if delta > 0 else -1.0
        steer = max(-1.0, min(1.0, steer))
        # Heading that will actually result (yaw limits), for the throttle maths.
        yaw = steer * k.YAW_MAX * turn_scale
        h1 = h + yaw * sgn * DT
        c1, s1 = math.cos(h1), math.sin(h1)
        v_long = vx * c1 + vy * s1
        v_side = -vx * s1 + vy * c1
        a_side = -v_side / DT
        room2 = a_max * a_max - a_side * a_side
        room = math.sqrt(room2) if room2 > 0 else 0.0

        # Speed after the tick should be v_target: undo drag/roll (step 9) approximately.
        roll = k.ROLL[0]
        vt = max(v_target, 0.0)
        v_pre = vt / max(1e-3, 1 - (k.DRAG * vt + roll) * DT)
        # Remaining sideways speed after step 8 (if not sliding it is 0).
        a_need = (v_pre - v_long) / DT
        if a_need >= 0:
            vv = max(abs(v_long), 1.0)
            revs = 1 if v_long < k.REV_LIMIT_SPEED else 0
            engine = min(k.ENGINE_ACCEL, k.ENGINE_POWER / vv) * revs * (1 - k.DAMAGE_POWER_LOSS * damage)
            a = min(a_need, room)
            throttle = 1.0 if engine <= 1e-9 else min(1.0, a / engine)
            if a_need > room:
                throttle = min(throttle, room / engine) if engine > 1e-9 else 0.0
        else:
            a = min(-a_need, room, k.BRAKE_ACCEL)
            throttle = -a / k.BRAKE_ACCEL if v_long > 0.5 else 0.0
        return throttle, steer, a_side
