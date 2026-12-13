"""Move ONE servo with the keyboard (first hardware test).

    python joint_test.py              # servo ID 9 (J1 right now, while its ID is temporary)
    python joint_test.py --id 1       # any other ID
    python joint_test.py --range 800  # allow +-800 ticks around the start (default +-400 = +-35 deg)

Keys:
    a / d   move -/+ (hold to keep moving)     A / D   4x bigger step
    [ / ]   step size smaller / bigger
    c       go back smoothly to the start position
    space   torque OFF / ON  (OFF = joint is free, turn it by hand to see the reading change)
    x       quit (servo keeps holding)

Needs elrobot_waveshare.py in the same folder (reuses its servo code).
"""
import argparse
import time

import elrobot_waveshare as ew

STEPS = [2, 5, 10, 20, 40, 80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=9)
    ap.add_argument("--range", type=int, default=400, help="max ticks either side of the start position")
    ap.add_argument("--port")
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()

    ser = ew.SimSerial() if a.sim else ew.open_port(a.port or ew.find_port())
    bus = ew.FeetechBus(ser)
    sid = a.id
    st = bus.read_state(sid)
    if st is None:
        raise SystemExit(f"Servo ID {sid} does not answer. Run: python diagnose.py")

    start = st["pos"]
    lo, hi = start - a.range, start + a.range
    target = float(start)
    bus.set_goals({sid: start})          # hold where it is -> no jump
    bus.set_torque([sid], True)
    torque = True
    step_i = 2
    glide = None                         # (t0, from, to) for the smooth return
    msg = "torque ON, holding. a/d to move."
    print("\x1b[2J", end="")

    try:
        with ew.Keyboard() as kb:
            last_draw = 0.0
            while True:
                now = time.monotonic()
                for k in kb.keys():
                    if k in "xX":
                        raise KeyboardInterrupt
                    if k in "adAD":
                        if not torque:
                            msg = "torque is OFF - press space"
                            continue
                        glide = None
                        d = STEPS[step_i] * (4 if k.isupper() else 1) * (1 if k.lower() == "d" else -1)
                        target = min(max(target + d, lo), hi)
                        msg = "at the limit of --range" if target in (lo, hi) else ""
                    elif k == "[":
                        step_i = max(0, step_i - 1)
                    elif k == "]":
                        step_i = min(len(STEPS) - 1, step_i + 1)
                    elif k == "c" and torque:
                        glide = (now, target, float(start))
                        msg = "returning to start"
                    elif k == " ":
                        torque = not torque
                        if torque:
                            p = bus.read_state(sid)
                            target = float(p["pos"]) if p else target
                            bus.set_goals({sid: round(target)})
                        bus.set_torque([sid], torque)
                        glide = None
                        msg = "torque ON" if torque else "torque OFF - joint is free"

                if glide:
                    s = ew.min_jerk((now - glide[0]) / 1.5)
                    target = glide[1] + s * (glide[2] - glide[1])
                    if s >= 1:
                        glide, msg = None, "back at start"
                if torque:
                    bus.set_goals({sid: round(target) % ew.TICKS})

                if now - last_draw > 0.1:
                    p = bus.read_state(sid) or {}
                    pos = p.get("pos", 0)
                    deg = (pos - start) * 360 / ew.TICKS
                    print("\x1b[H"
                          f"  Servo ID {sid}   torque {'ON ' if torque else 'OFF'}   "
                          f"step {STEPS[step_i]} ticks ({STEPS[step_i] * 360 / ew.TICKS:.1f} deg)\x1b[K\n\n"
                          f"  position {pos:5d}   target {round(target) % ew.TICKS:5d}   "
                          f"from start {deg:+7.1f} deg\x1b[K\n"
                          f"  load {p.get('load', 0):6.1f} %   temp {p.get('temp', 0):3d} C   "
                          f"supply {p.get('volt', 0):4.1f} V\x1b[K\n"
                          f"  allowed  {lo % ew.TICKS} .. {hi % ew.TICKS}  (start {start})\x1b[K\n\n"
                          f"  a/d move   A/D big move   [ ] step   c start   space torque   x quit\x1b[K\n"
                          f"  > {msg}\x1b[K\x1b[J", end="", flush=True)
                    last_draw = now
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\n\nquit. Servo {sid} is {'holding its position' if torque else 'free (torque off)'}.")
        ser.close()


if __name__ == "__main__":
    main()
