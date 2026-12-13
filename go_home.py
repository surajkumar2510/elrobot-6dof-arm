"""Move the ElRobot slowly and smoothly to HOME.

HOME = the ZERO pose (grey in home_pose.png): arm straight ahead, upper arm vertical,
forearm horizontal pointing forward, wrist straight. The gripper is left as it is.

    python go_home.py                 # go to HOME (zero pose) and hold it
    python go_home.py --rest          # go to the folded REST pose instead (saved at the end of --calibrate)
    python go_home.py --rest --relax  # go to REST, then torque off so the servos can cool
    python go_home.py --set-rest      # save the arm's CURRENT pose as the REST pose
    python go_home.py --speed 10      # deg/s for the fastest joint (default 15, max 30)
    python go_home.py --sim           # test without the robot

--relax only works with --rest: in the zero pose the arm sticks out and would drop.

Safety:
  - starts by holding the arm exactly where it is (no jump)
  - all joints move together on one smooth curve (gentle start and stop), slowly
  - every goal is kept inside the calibrated joint ranges
  - any joint over 80 % load (3 checks in a row) or 65 C -> stops and holds
  - Ctrl+C stops at once and holds the current position
  - at the end, a gentle closed-loop correction brings every joint within ~0.2 deg
Needs elrobot_waveshare.py, elrobot_limits.json and joint_zero.json in the same folder.
"""
import argparse
import json
import time

import elrobot_waveshare as ew

IDS = [1, 2, 3, 4, 5, 6, 7, 8]
NAMES = {1: "J1", 2: "J2", 3: "J3", 4: "J4", 5: "J5", 6: "J6", 7: "J7", 8: "gripper"}
LOAD_LIMIT = 80.0
TEMP_LIMIT = 65
RATE_HZ = 50


def load_cfg():
    if not ew.LIMITS_FILE.exists():
        raise SystemExit("elrobot_limits.json missing - run: python elrobot_waveshare.py --calibrate")
    data = json.loads(ew.LIMITS_FILE.read_text())
    lo = {int(k): v["min"] + ew.MARGIN for k, v in data["limits"].items()}
    hi = {int(k): v["max"] - ew.MARGIN for k, v in data["limits"].items()}
    home = {int(k): v for k, v in data.get("home", {}).items()}
    return data, lo, hi, home


def read_all(bus):
    out = {}
    for s in IDS:
        st = bus.read_state(s)
        if st is None:
            raise SystemExit(f"Servo {s} not answering - run: python elrobot_waveshare.py --scan")
        out[s] = st
    return out


def write_goals(bus, goals, speed_ticks):
    vals = {}
    for s, u in goals.items():
        t = int(round(u)) % ew.TICKS
        vals[s] = bytes([30, t & 0xFF, t >> 8, 0, 0, speed_ticks & 0xFF, speed_ticks >> 8])
    bus.sync_write(ew.REG_ACC, vals)


def fine_tune(bus, goal, lo, hi, tol_ticks=2, max_offset_deg=4.0, rounds=20):
    """Closed-loop correction after the move. Gravity and the servo's own deadband leave a
    small error; nudge each goal by the measured error until every joint is within
    tol_ticks (2 ticks = 0.18 deg). The extra offset is capped so it can never push hard."""
    time.sleep(0.8)  # let the arm settle first
    max_off = max_offset_deg * ew.TICKS / 360
    cmd = dict(goal)
    err = {}
    for _ in range(rounds):
        err = {}
        for s in IDS:
            st = bus.read_state(s)
            if st is not None:
                err[s] = ew.wrap_diff(round(goal[s]) % ew.TICKS, st["pos"])
        todo = {s: e for s, e in err.items() if abs(e) > tol_ticks}
        if not todo:
            break
        for s, e in todo.items():
            c = cmd[s] + 0.7 * e
            c = min(max(c, goal[s] - max_off, lo[s]), goal[s] + max_off, hi[s])
            cmd[s] = c
        write_goals(bus, {s: cmd[s] for s in todo}, 150)
        time.sleep(0.25)
    return {s: err.get(s, 0) for s in IDS}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=15.0, help="deg/s of the fastest-moving joint (max 30)")
    ap.add_argument("--rest", action="store_true", help="go to the folded REST pose instead of the zero pose")
    ap.add_argument("--relax", action="store_true", help="torque OFF after arriving (only with --rest)")
    ap.add_argument("--set-rest", action="store_true", help="save the current pose as the REST pose")
    ap.add_argument("--port")
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()

    if a.relax and not a.rest:
        raise SystemExit("--relax is only allowed with --rest (in the zero pose the arm would drop).")
    data, lo, hi, home = load_cfg()
    ser = ew.SimSerial() if a.sim else ew.open_port(a.port or ew.find_port())
    bus = ew.FeetechBus(ser)
    states = read_all(bus)
    now = {s: ew.unwrap_into(states[s]["pos"], lo[s], hi[s]) for s in IDS}

    if a.set_rest:
        data["home"] = {str(s): now[s] for s in IDS}
        ew.LIMITS_FILE.write_text(json.dumps(data, indent=2))
        print("Current pose saved as REST:", {NAMES[s]: now[s] for s in IDS})
        ser.close()
        return

    if a.rest:
        if len(home) < len(IDS):
            raise SystemExit("No REST pose saved. Put the arm in a safe resting pose and run: python go_home.py --set-rest")
        target = dict(home)
        label = "REST"
    else:
        zero_file = ew.LIMITS_FILE.with_name("joint_zero.json")
        if not zero_file.exists():
            raise SystemExit("joint_zero.json missing - run: python calibrate_zero.py")
        zero = {int(k): v["zero_tick"] for k, v in json.loads(zero_file.read_text()).items()}
        target = {s: ew.unwrap_into(zero[s], lo[s], hi[s]) for s in zero}
        target[8] = now[8]  # leave the gripper as it is
        label = "HOME (zero pose)"

    goal = {s: min(max(target[s], lo[s]), hi[s]) for s in IDS}
    dist = {s: goal[s] - now[s] for s in IDS}
    biggest = max(abs(d) for d in dist.values()) * 360 / ew.TICKS
    speed = min(max(a.speed, 3.0), 30.0)
    # smoothstep-5 peaks at 1.875x the average speed -> size the duration so the PEAK = speed
    duration = max(2.0, 1.875 * biggest / speed)
    print(f"Going to {label}: largest joint move {biggest:.0f} deg, {duration:.1f} s. Ctrl+C = stop and hold.")
    if biggest < 0.5:
        print(f"Already at {label}.")

    # hold where we are first (no jump), then torque on
    write_goals(bus, now, 200)
    bus.set_torque(IDS, True)
    time.sleep(0.2)

    peak_ticks = speed * 1.6 * ew.TICKS / 360  # servo speed cap a bit above the planned peak
    strikes = {s: 0 for s in IDS}
    t0 = time.monotonic()
    i = 0
    stopped = None
    try:
        while True:
            t = time.monotonic() - t0
            x = min(t / duration, 1.0)
            s5 = x ** 3 * (10 - 15 * x + 6 * x * x)  # minimum-jerk: zero speed + accel at both ends
            cur = {s: now[s] + s5 * dist[s] for s in IDS}
            write_goals(bus, cur, max(60, int(peak_ticks)))

            sid = IDS[i % len(IDS)]  # check one servo per cycle
            st = bus.read_state(sid)
            if st is not None:
                bad = abs(st["load"]) > LOAD_LIMIT or st["temp"] > TEMP_LIMIT
                strikes[sid] = strikes[sid] + 1 if bad else 0
                if strikes[sid] >= 3:
                    stopped = f"{NAMES[sid]} load {abs(st['load']):.0f}% / {st['temp']} C"
                    break
            print(f"\r  {x * 100:5.1f} %   ", end="", flush=True)
            if x >= 1.0:
                break
            i += 1
            time.sleep(1 / RATE_HZ)
    except KeyboardInterrupt:
        stopped = "Ctrl+C"

    if stopped:
        held = read_all(bus)
        write_goals(bus, {s: held[s]["pos"] for s in IDS}, 200)
        print(f"\nSTOPPED ({stopped}). The arm is holding where it is.")
    else:
        err = fine_tune(bus, goal, lo, hi)
        worst = max(err, key=lambda s: abs(err[s]))
        print(f"\nAt {label}: largest error {abs(err[worst]) * 360 / ew.TICKS:.2f} deg ({NAMES[worst]})")
        print("  " + "  ".join(f"{NAMES[s]} {err[s] * 360 / ew.TICKS:+.2f}" for s in IDS))
        if a.relax:
            bus.set_torque(IDS, False)
            print("Torque OFF - the arm is resting.")
        else:
            print(f"Holding {label}." + ("" if a.rest else " To power down: python go_home.py --rest --relax"))
    ser.close()


if __name__ == "__main__":
    main()
