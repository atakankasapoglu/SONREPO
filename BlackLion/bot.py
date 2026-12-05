"""Race Against Machine bot: entry point, message loop and safety net.

- Unknown JSON fields are ignored; messages of unknown type are skipped.
- Every tick is answered, whatever happens: on any error a safe fallback command is sent.
- Answers go to stdout (flushed), everything else to stderr.
"""

import gc
import json
import math
import time
import os
import signal
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baseline import BaselineDriver  # noqa: E402
from driver import Driver  # noqa: E402


def err(*a):
    print(*a, file=sys.stderr, flush=True)


class Fallback:
    """Minimal centerline follower used if the real driver cannot start or keeps failing."""

    def __init__(self, init):
        self.me = init.get("you", 0) if isinstance(init, dict) else 0
        try:
            self.points = init["track"]["points"]
        except Exception:  # noqa: BLE001
            self.points = []

    def drive(self, msg):
        car = next((c for c in msg.get("cars", ()) if c.get("id") == self.me), None)
        if car is None or not self.points:
            return 0.3, 0.0, 0, None
        n = len(self.points)
        x, y = car["x"], car["y"]
        i = min(range(n), key=lambda q: (self.points[q][0] - x) ** 2 + (self.points[q][1] - y) ** 2)
        tx, ty = self.points[(i + 4) % n][0], self.points[(i + 4) % n][1]
        diff = (math.atan2(ty - y, tx - x) - car["heading"] + math.pi) % (2 * math.pi) - math.pi
        speed = math.hypot(car["vx"], car["vy"])
        return (1.0 if speed < 10 else -0.3), max(-1.0, min(1.0, diff * 2)), 0, None


class TickTimeout(BaseException):
    """Raised by the watchdog; a BaseException so no `except Exception` inside the driver eats it."""


WATCHDOG_S = 0.012  # a tick that takes longer is cut off and answered with the last command


def _on_alarm(signum, frame):
    raise TickTimeout()


def main():
    driver = None
    fallback = None
    errors = 0
    ticks = 0
    stdin = sys.stdin
    use_alarm = hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM")
    if use_alarm:
        try:
            signal.signal(signal.SIGALRM, _on_alarm)
        except (ValueError, OSError):
            use_alarm = False
    last_cmd = (0.2, 0.0)
    need_repair = False
    while True:
        line = stdin.readline()
        if not line:
            break
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        if kind == "init":
            fallback = Fallback(msg)
            try:
                driver = Driver(msg)
            except Exception:  # noqa: BLE001
                err("[err] init failed, trying the baseline driver\n" + traceback.format_exc())
                try:
                    driver = BaselineDriver(msg)
                except Exception:  # noqa: BLE001
                    err("[err] baseline failed too, using the fallback driver\n" + traceback.format_exc())
                    driver = None
            # No surprise pauses from the cyclic garbage collector during the race: everything
            # built so far is frozen, and young objects are collected between ticks (cheap).
            gc.collect()
            gc.freeze()
            gc.disable()
            continue
        if kind != "tick":
            continue

        throttle, steer, boost, draw = 0.2, 0.0, 0, None
        t_tick = time.perf_counter()
        try:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, WATCHDOG_S)
            try:
                if driver is not None and errors < 50:
                    throttle, steer, boost, draw = driver.drive(msg)
                elif fallback is not None:
                    throttle, steer, boost, draw = fallback.drive(msg)
            finally:
                if use_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
        except TickTimeout:
            throttle, steer = last_cmd
            boost, draw = 0, None
            need_repair = True
            err(f"[watchdog] tick {msg.get('tick')} cut off after {1000 * (time.perf_counter() - t_tick):.1f} ms")
        except Exception:  # noqa: BLE001
            errors += 1
            if errors <= 5:
                err(f"[err] tick {msg.get('tick')}: " + traceback.format_exc())
            try:
                if fallback is not None:
                    throttle, steer, boost, draw = fallback.drive(msg)
            except Exception:  # noqa: BLE001
                throttle, steer, boost, draw = 0.2, 0.0, 0, None
        if not (isinstance(throttle, (int, float)) and math.isfinite(throttle)):
            throttle = 0.0
        if not (isinstance(steer, (int, float)) and math.isfinite(steer)):
            steer = 0.0
        # Full precision (repr round-trips exactly): the grip estimator inverts the physics with
        # these very numbers, so the engine must receive exactly them.
        sys.stdout.write(f"{float(throttle)!r} {float(steer)!r} {1 if boost else 0}\n")
        sys.stdout.flush()
        last_cmd = (float(throttle), float(steer))
        if need_repair:
            need_repair = False
            try:
                if driver is not None and hasattr(driver, "repair"):
                    driver.repair()
            except Exception:  # noqa: BLE001
                err("[err] repair failed\n" + traceback.format_exc())
                driver = None  # the fallback drives from now on
        took = time.perf_counter() - t_tick
        if took > 0.008:
            prof = getattr(driver, "prof", None) or []
            parts = " ".join(f"{b[0]}={1000 * (b[1] - a[1]):.1f}" for a, b in zip(prof, prof[1:]))
            err(f"[slow] tick {msg.get('tick')} {1000 * took:.1f} ms {parts}")
        if draw:
            err(draw)
        ticks += 1
        if ticks % 20 == 0:
            gc.collect(0)  # right after answering (cheap, ~0.1 ms)


if __name__ == "__main__":
    main()
