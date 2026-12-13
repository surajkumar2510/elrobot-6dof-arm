"""Joint angles (URDF radians) <-> servo ticks for the ElRobot on the direct Waveshare bus.

Uses two files made by the calibration scripts:
  elrobot_limits.json  (elrobot_waveshare.py --calibrate)  each joint's safe tick range
  joint_zero.json      (calibrate_zero.py)                 tick at the URDF zero pose + direction
ElRobot joints are direct-drive, so  q = sign * (tick - zero) * 2*pi / 4096.
"""
import json
import math
from pathlib import Path

import elrobot_waveshare as ew

HERE = Path(__file__).parent
ZERO_FILE = HERE / "joint_zero.json"
ARM_IDS = [1, 2, 3, 4, 5, 6, 7]
GRIPPER_ID = 8
K = ew.TICKS / (2 * math.pi)  # ticks per radian


def load_limits():
    if not ew.LIMITS_FILE.exists():
        raise SystemExit("elrobot_limits.json missing - run: python elrobot_waveshare.py --calibrate")
    data = json.loads(ew.LIMITS_FILE.read_text())
    lo = {int(k): v["min"] + ew.MARGIN for k, v in data["limits"].items()}
    hi = {int(k): v["max"] - ew.MARGIN for k, v in data["limits"].items()}
    return lo, hi


class JointMap:
    def __init__(self, require_zero=True):
        self.lo, self.hi = load_limits()
        self.zero, self.sign = {}, {}
        if ZERO_FILE.exists():
            d = json.loads(ZERO_FILE.read_text())
            for k, v in d.items():
                sid = int(k)
                # express the zero tick in the same unwrapped frame as the limits
                self.zero[sid] = ew.unwrap_into(v["zero_tick"], self.lo[sid], self.hi[sid])
                self.sign[sid] = v["sign"]
        elif require_zero:
            raise SystemExit("joint_zero.json missing - run: python calibrate_zero.py")

    def raw_to_q(self, raw: dict) -> list:
        return [self.sign[s] * (ew.unwrap_into(raw[s], self.lo[s], self.hi[s]) - self.zero[s]) / K
                for s in ARM_IDS]

    def q_to_ticks(self, q) -> dict:
        """Unwrapped goal ticks, clamped into the calibrated range."""
        out = {}
        for s, qi in zip(ARM_IDS, q):
            t = self.zero[s] + self.sign[s] * qi * K
            out[s] = round(min(max(t, self.lo[s]), self.hi[s]))
        return out

    def q_limits(self):
        """Joint limits in radians implied by the calibrated tick ranges."""
        lo, hi = [], []
        for s in ARM_IDS:
            a = self.sign[s] * (self.lo[s] - self.zero[s]) / K
            b = self.sign[s] * (self.hi[s] - self.zero[s]) / K
            lo.append(min(a, b))
            hi.append(max(a, b))
        return lo, hi

    def gripper_tick(self, open_frac: float, open_is_max: bool = True) -> int:
        f = open_frac if open_is_max else 1.0 - open_frac
        g = GRIPPER_ID
        return round(self.lo[g] + f * (self.hi[g] - self.lo[g]))
