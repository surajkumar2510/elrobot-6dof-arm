"""Check every joint one by one with a small swing (arm mounted, all 8 servos connected).

    python check_joints.py              # +-10 deg per joint (gripper +-6), Enter between joints
    python check_joints.py --deg 15     # bigger swing
    python check_joints.py --auto       # no Enter needed, runs J1 -> gripper in a row
    python check_joints.py --only 3     # just one joint
    Ctrl+C at any time: the moving joint goes back to its start and everything holds.

All joints are switched on and HOLD their current pose first, so nothing drops.
At the end you get a table: how far each joint actually moved and its peak load.
Needs elrobot_waveshare.py in the same folder.
"""
import argparse
import math
import time

import elrobot_waveshare as ew

NAMES = {1: "J1 base rotate", 2: "J2 shoulder", 3: "J3 upper arm", 4: "J4 elbow",
         5: "J5 forearm roll", 6: "J6 wrist pitch", 7: "J7 wrist roll", 8: "gripper"}


def swing(bus, sid, start, amp, period):
    """+amp, back, -amp, back (one smooth sine cycle). Returns (max_dev_ticks, peak_load)."""
    t0 = time.monotonic()
    max_dev = peak = 0.0
    while True:
        t = time.monotonic() - t0
        if t >= period:
            break
        goal = start + amp * math.sin(2 * math.pi * t / period)
        bus.set_goals({sid: round(goal) % ew.TICKS})
        p = bus.read_state(sid)
        if p:
            dev = abs(ew.wrap_diff(p["pos"], start))
            max_dev, peak = max(max_dev, dev), max(peak, abs(p["load"]))
            print(f"\r    position {p['pos']:5d}  ({ew.wrap_diff(p['pos'], start) * 360 / ew.TICKS:+6.1f} deg)"
                  f"  load {p['load']:6.1f}%   ", end="", flush=True)
        time.sleep(0.02)
    bus.set_goals({sid: start})
    time.sleep(0.6)
    print()
    return max_dev, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deg", type=float, default=10.0, help="swing each side (max 30)")
    ap.add_argument("--period", type=float, default=3.0, help="seconds per swing")
    ap.add_argument("--auto", action="store_true", help="don't wait for Enter between joints")
    ap.add_argument("--only", type=int, help="test only this servo ID")
    ap.add_argument("--port")
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()

    deg = min(abs(a.deg), 30.0)
    ser = ew.SimSerial() if a.sim else ew.open_port(a.port or ew.find_port())
    bus = ew.FeetechBus(ser)

    ids = [a.only] if a.only else list(range(1, 9))
    starts = {}
    for sid in range(1, 9):
        p = bus.read_state(sid)
        if p is None:
            if sid in ids:
                raise SystemExit(f"Servo {sid} ({NAMES[sid]}) does not answer. Run: python elrobot_waveshare.py --scan")
            continue
        starts[sid] = p["pos"]
    # hold every joint where it is (no jump), then switch torque on
    bus.set_goals(starts)
    bus.set_torque(list(starts), True)
    print(f"All joints holding. Swing: +-{deg:.0f} deg (gripper +-{min(deg, 6):.0f}), {a.period:.0f} s each.")
    print("Keep hands and objects clear of the arm.\n")

    results = []
    try:
        for sid in ids:
            d = min(deg, 6.0) if sid == 8 else deg
            print(f"[{sid}] {NAMES[sid]}  (+-{d:.0f} deg)")
            if not a.auto:
                ans = input("    Enter = move, s = skip, q = quit: ").strip().lower()
                if ans == "q":
                    break
                if ans == "s":
                    print()
                    continue
            max_dev, peak = swing(bus, sid, starts[sid], d * ew.TICKS / 360, a.period)
            moved = max_dev * 360 / ew.TICKS
            ok = moved > 0.6 * d
            results.append((sid, d, moved, peak, ok))
            print(f"    -> moved {moved:.1f} of {d:.0f} deg, peak load {peak:.0f}%  "
                  f"{'OK' if ok else 'CHECK: barely moved (blocked? loose horn? wrong ID?)'}\n")
    except KeyboardInterrupt:
        print("\n  stopped - returning to start positions")
        bus.set_goals(starts)
        time.sleep(1.0)

    if results:
        print("\n  joint              asked   moved   peak load")
        for sid, d, moved, peak, ok in results:
            flag = "" if ok else "   <-- check"
            flag += "   <-- high load" if peak > 70 else ""
            print(f"  {NAMES[sid]:17s} {d:5.0f}   {moved:5.1f}   {peak:6.0f}%{flag}")
    print("\nDone. All joints are holding their start pose (power off or run with torque off to release).")
    ser.close()


if __name__ == "__main__":
    main()
