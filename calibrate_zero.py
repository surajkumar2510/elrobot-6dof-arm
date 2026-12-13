"""Zero-pose calibration: links IK angles to servo ticks. Run ONCE, after
`python elrobot_waveshare.py --calibrate`.

Step 1: torque goes OFF on J1-J7 (HOLD THE ARM). Put it in the URDF zero pose:
    - base turned so the arm points straight ahead
    - upper arm (J2-J3 segment) straight up, vertical
    - forearm horizontal, pointing forward
    - wrist straight: gripper in line with the forearm, jaws opening left/right
  (See https://normacore.dev/elrobot-urdf/ with every slider at 0.) Press Enter.
Step 2: each joint is nudged +8 deg. The script says what you should see.
  Answer y if it moved that way, n to flip that joint's direction.

Writes joint_zero.json.
"""
import json
import time

import numpy as np

import elrobot_waveshare as ew
from joint_map import ARM_IDS, ZERO_FILE, K, load_limits
from kinematics import ElRobotKinematics

URDF = ew.Path(__file__).with_name("urdf") / "elrobot_follower.urdf"
NUDGE_DEG = 8.0

VIEW = {(0, +1): "from the robot's LEFT side", (0, -1): "from the robot's RIGHT side",
        (1, +1): "from BEHIND the robot, looking forward", (1, -1): "from IN FRONT of the robot",
        (2, +1): "from ABOVE", (2, -1): "from ABOVE"}


def describe(kin, j):
    _, frames = kin.fk_all(np.zeros(7))
    axis = frames[j][1]
    k = int(np.argmax(np.abs(axis)))
    s = int(np.sign(axis[k]))
    sense = ("COUNTER-CLOCKWISE" if s > 0 else "CLOCKWISE") if k == 2 else "CLOCKWISE"
    dq = np.zeros(7)
    dq[j] = np.deg2rad(NUDGE_DEG)
    d = kin.fk(dq)[:3, 3] - kin.fk(np.zeros(7))[:3, 3]
    tip = ""
    if np.linalg.norm(d) > 0.004:
        kk = int(np.argmax(np.abs(d)))
        words = [("right", "left"), ("forward", "backward"), ("up", "down")][kk]
        tip = f", the gripper tip goes {words[0] if d[kk] > 0 else words[1]}"
    return f"seen {VIEW[(k, s)]} it turns {sense}{tip}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--signs-only", action="store_true", help="keep zero ticks, redo the direction test")
    a = ap.parse_args()

    lo, hi = load_limits()
    kin = ElRobotKinematics(URDF)
    ser = ew.open_port(a.port or ew.find_port())
    bus = ew.FeetechBus(ser)

    def read_raw():
        out = {}
        for s in ARM_IDS:
            p = bus.read_state(s)
            if p is None:
                raise SystemExit(f"servo {s} not answering")
            out[s] = p["pos"]
        return out

    if a.signs_only and ZERO_FILE.exists():
        d = json.loads(ZERO_FILE.read_text())
        zero = {int(k): v["zero_tick"] for k, v in d.items()}
        sign = {int(k): v["sign"] for k, v in d.items()}
    else:
        print(__doc__)
        input("Press Enter to switch torque OFF on J1-J7 (hold the arm!)...")
        bus.set_torque(ARM_IDS, False)
        input("Pose the arm in the zero pose, keep holding it, then press Enter...")
        zero = read_raw()
        sign = {s: 1 for s in ARM_IDS}
        for s in ARM_IDS:
            if not (lo[s] <= ew.unwrap_into(zero[s], lo[s], hi[s]) <= hi[s]):
                print(f"  note: J{s} zero is outside its calibrated range - re-check the pose or ranges")
        print("zero ticks:", zero)

    # hold the zero pose
    raw = read_raw()
    bus.set_goals(raw)
    bus.set_torque(ARM_IDS, True)
    print("\nTorque ON, holding. You can let go. Each joint now moves +8 deg and back.\n")
    time.sleep(1.0)
    for j, s in enumerate(ARM_IDS):
        while True:
            print(f"J{s}: expected - {describe(kin, j)}")
            base = ew.unwrap_into(raw[s], lo[s], hi[s])
            goal = base + sign[s] * np.deg2rad(NUDGE_DEG) * K
            goal = min(max(goal, lo[s]), hi[s])
            bus.set_goals({s: round(goal) % ew.TICKS})
            time.sleep(1.2)
            ans = input("    did it move that way?  y = yes,  n = no (flip),  r = repeat: ").strip().lower()
            bus.set_goals({s: raw[s]})
            time.sleep(1.0)
            if ans == "n":
                sign[s] *= -1
                print("    direction flipped - watch again to confirm")
                continue
            if ans == "r":
                continue
            break

    ZERO_FILE.write_text(json.dumps({str(s): {"zero_tick": zero[s], "sign": sign[s]} for s in ARM_IDS}, indent=2))
    print(f"\nSaved {ZERO_FILE.name}. The arm is holding. Next: python hand_teleop.py --sim, then python hand_teleop.py")
    ser.close()


if __name__ == "__main__":
    main()
