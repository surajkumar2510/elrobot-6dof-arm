"""Simple automatic movement for ONE servo: smooth swing left/right, then back to start.

    python simple_move.py                 # servo ID 9 (J1 now), +-30 deg, 3 swings
    python simple_move.py --deg 45 --times 5 --id 9
    Ctrl+C stops and returns to the start position.

Needs elrobot_waveshare.py in the same folder.
"""
import argparse
import math
import time

import elrobot_waveshare as ew


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=9)
    ap.add_argument("--deg", type=float, default=30.0, help="swing size each side (max 60)")
    ap.add_argument("--times", type=int, default=3, help="number of swings")
    ap.add_argument("--period", type=float, default=3.0, help="seconds per swing (bigger = slower)")
    ap.add_argument("--port")
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()

    deg = min(abs(a.deg), 60.0)
    ser = ew.SimSerial() if a.sim else ew.open_port(a.port or ew.find_port())
    bus = ew.FeetechBus(ser)
    st = bus.read_state(a.id)
    if st is None:
        raise SystemExit(f"Servo ID {a.id} does not answer. Run: python diagnose.py")

    start = st["pos"]
    amp = deg * ew.TICKS / 360
    bus.set_goals({a.id: start})
    bus.set_torque([a.id], True)
    print(f"Servo {a.id}: swinging +-{deg:.0f} deg, {a.times} times. Ctrl+C to stop.")

    total = a.times * a.period
    t0 = time.monotonic()
    try:
        while True:
            t = time.monotonic() - t0
            if t >= total:
                break
            # smooth sine swing, with a gentle ramp in and out
            ramp = min(1.0, t / 1.0, (total - t) / 1.0)
            goal = start + ramp * amp * math.sin(2 * math.pi * t / a.period)
            bus.set_goals({a.id: round(goal) % ew.TICKS})
            p = bus.read_state(a.id) or {}
            print(f"\r  t={t:5.1f}s  position {p.get('pos', 0):5d}  "
                  f"({(p.get('pos', start) - start) * 360 / ew.TICKS:+6.1f} deg)  "
                  f"load {p.get('load', 0):5.1f}%   ", end="", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n  stopped")
    bus.set_goals({a.id: start})
    time.sleep(1.0)
    print(f"\nDone. Servo {a.id} is back at its start position and holding.")
    ser.close()


if __name__ == "__main__":
    main()
