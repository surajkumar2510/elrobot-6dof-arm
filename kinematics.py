"""ElRobot follower kinematics straight from the repo URDF.

- Parses hardware/elrobot/simulation/elrobot_follower.urdf (no ROS / pinocchio needed).
- Forward kinematics for the 7 arm joints (rev_motor_01..07), gripper excluded.
- Geometric Jacobian, and a damped-least-squares IK with:
    * position + (weighted) orientation error,
    * joint-limit clamping with a soft margin,
    * null-space pull toward a comfortable "rest" posture (the arm is 7-DOF,
      so it is redundant for a 6-DOF pose target).

All frames are the URDF base frame (metres, radians).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = [f"rev_motor_0{i}" for i in range(1, 8)]
GRIPPER_JOINT = "rev_motor_08"
TCP_OFFSET = np.array([-0.0035, 0.0885, 0.0005])


# --------------------------------------------------------------------------- #
# small SE(3) helpers
# --------------------------------------------------------------------------- #
def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def axis_angle_R(axis, angle):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def make_T(R=np.eye(3), p=np.zeros(3)):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rot_log(R):
    """SO(3) log -> rotation vector (axis * angle)."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-6:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-4:
        # near 180 deg: pick axis from the diagonal
        A = (R + np.eye(3)) / 2
        ax = np.sqrt(np.clip(np.diag(A), 0, None))
        k = int(np.argmax(ax))
        ax[(k + 1) % 3] = np.copysign(ax[(k + 1) % 3], A[k, (k + 1) % 3])
        ax[(k + 2) % 3] = np.copysign(ax[(k + 2) % 3], A[k, (k + 2) % 3])
        return th * ax / np.linalg.norm(ax)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


# --------------------------------------------------------------------------- #
# URDF chain
# --------------------------------------------------------------------------- #
@dataclass
class Joint:
    name: str
    jtype: str
    parent: str
    child: str
    T_origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _parse_urdf(path: Path) -> dict[str, Joint]:
    root = ET.parse(path).getroot()
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        ax = j.find("axis")
        axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([0, 0, 1.0])
        lim = j.find("limit")
        lo = float(lim.get("lower")) if lim is not None else 0.0
        up = float(lim.get("upper")) if lim is not None else 0.0
        joints[j.get("name")] = Joint(
            j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
            make_T(rpy_to_R(*rpy), xyz), axis / np.linalg.norm(axis), lo, up,
        )
    return joints


class ElRobotKinematics:
    """FK / IK for the 7 arm joints of the ElRobot follower."""

    def __init__(self, urdf_path: str | Path, tcp_offset: np.ndarray | None = None):
        self.urdf_path = Path(urdf_path)
        self.joints = _parse_urdf(self.urdf_path)
        by_child = {j.child: j for j in self.joints.values()}

        # Walk from the gripper base link back to base_link, collecting the chain.
        last_arm = self.joints[ARM_JOINTS[-1]]
        chain = []
        link = last_arm.child
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.parent
        self.chain: list[Joint] = list(reversed(chain))
        self.arm_idx = [i for i, j in enumerate(self.chain) if j.name in ARM_JOINTS]
        assert [self.chain[i].name for i in self.arm_idx] == ARM_JOINTS, "unexpected URDF chain"

        self.lower = np.array([self.joints[n].lower for n in ARM_JOINTS])
        self.upper = np.array([self.joints[n].upper for n in ARM_JOINTS])
        # Tool-centre-point (pinch point between the jaw tips) in the Gripper_Base link frame.
        # Measured from the jaw STL meshes of the repo URDF.
        self.tcp_offset = TCP_OFFSET.copy() if tcp_offset is None else np.asarray(tcp_offset, float)

    # ---------------- forward kinematics ----------------
    def fk_all(self, q: np.ndarray):
        """Return (T_tcp, list of joint frames (origin, world axis)) for Jacobian use."""
        T = np.eye(4)
        frames = []
        k = 0
        for j in self.chain:
            T = T @ j.T_origin
            if j.jtype == "revolute":
                frames.append((T[:3, 3].copy(), T[:3, :3] @ j.axis))
                T = T @ make_T(axis_angle_R(j.axis, q[k]))
                k += 1
        T_tcp = T @ make_T(p=self.tcp_offset)
        return T_tcp, frames

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.fk_all(q)[0]

    def joint_positions(self, q: np.ndarray) -> np.ndarray:
        """World positions of every joint + TCP, for drawing a stick figure."""
        T_tcp, frames = self.fk_all(q)
        return np.vstack([np.zeros(3)] + [f[0] for f in frames] + [T_tcp[:3, 3]])

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_tcp, frames = self.fk_all(q)
        p = T_tcp[:3, 3]
        J = np.zeros((6, len(q)))
        for i, (o, z) in enumerate(frames):
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J, T_tcp

    # ---------------- inverse kinematics ----------------
    def ik(
        self,
        T_target: np.ndarray,
        q_init: np.ndarray,
        q_rest: np.ndarray | None = None,
        rot_weight: float = 0.3,
        damping: float = 0.02,
        iters: int = 40,
        max_step: float = 0.15,
        nullspace_gain: float = 0.05,
        tol_pos: float = 1e-3,
        tol_rot: float = 1e-2,
    ) -> tuple[np.ndarray, float, float]:
        """Damped least squares IK. Returns (q, pos_err_m, rot_err_rad).

        rot_weight=0 -> position-only IK (orientation is left to the null space).
        The solver never leaves the URDF joint limits (with a 2 deg margin).
        """
        q = np.array(q_init, float)
        q_rest = q if q_rest is None else np.asarray(q_rest, float)
        margin = np.deg2rad(2.0)
        lo, hi = self.lower + margin, self.upper - margin
        W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])
        pe = re = np.inf
        for _ in range(iters):
            J, T = self.jacobian(q)
            e_p = T_target[:3, 3] - T[:3, 3]
            e_r = rot_log(T_target[:3, :3] @ T[:3, :3].T)
            pe, re = np.linalg.norm(e_p), np.linalg.norm(e_r)
            if pe < tol_pos and (rot_weight == 0 or re < tol_rot):
                break
            e = W @ np.concatenate([e_p, e_r])
            Jw = W @ J
            JJt = Jw @ Jw.T + (damping ** 2) * np.eye(6)
            J_pinv = Jw.T @ np.linalg.solve(JJt, np.eye(6))
            dq = J_pinv @ e
            # secondary task: stay near the rest posture
            N = np.eye(len(q)) - J_pinv @ Jw
            dq += N @ (nullspace_gain * (q_rest - q))
            n = np.max(np.abs(dq))
            if n > max_step:
                dq *= max_step / n
            q = np.clip(q + dq, lo, hi)
        return q, pe, re
