"""Webcam hand tracking -> ElRobot gripper (TCP), on the direct Waveshare bus.

    python hand_teleop.py --sim     # webcam + simulated arm drawn on screen, no robot
    python hand_teleop.py           # real robot (needs elrobot_limits.json + joint_zero.json)

Keys (click the camera window first):
    SPACE   clutch: engage / release. While engaged the gripper copies how your WRIST moves
            and turns since the moment you engaged. Release, move your hand back, engage again.
    1 2 3   speed: 1 = SLOW (default), 2 = medium, 3 = normal
    f       (while released) flip the camera image: none / horizontal / vertical / 180
    c       (while released) direction setup: show RIGHT, UP, FORWARD with your hand
    h       go to the rest pose (while released)
    o       (while released) orientation: full (follows wrist rotation) / none (keeps its angle)
    + / -   movement scale
    t       torque off / on (HOLD THE ARM first)
    q/Esc   quit (arm keeps holding)
Pinch thumb + index to close the gripper, open your fingers to open it.

How it stays smooth and responsive: the camera + hand tracking run in their own thread
(newest frame only, no buffering) and the robot is driven by a separate fixed 50 Hz loop,
so the arm glides continuously instead of jumping from camera frame to camera frame.

Safety: slow speed presets, smooth acceleration, motion eases in after SPACE, the gripper
can't move more than 15 cm from where you engaged, jitter and tracking glitches are ignored,
the arm brakes smoothly when your hand is not seen, and any joint that strains
(load > 80 %) or overheats stops the arm and relaxes it.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from hand_tracker import HAND_CONNECTIONS, HandPose, HandTracker, OneEuro, smooth_rotation
from kinematics import ElRobotKinematics, axis_angle_R, rot_log

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("teleop")
HERE = Path(__file__).parent
URDF_PATH = HERE / "urdf" / "elrobot_follower.urdf"
CONTROL_HZ = 50
SETTINGS_FILE = HERE / "camera_settings.json"   # written by the 'f' and 'c' keys
FLIPS = ["none", "horizontal", "vertical", "180"]


# --------------------------------------------------------------------------- #
# settings - tune these
# --------------------------------------------------------------------------- #
@dataclass
class CameraConfig:
    index: int = 0
    width: int = 640    # 640x480 keeps hand tracking fast (less latency)
    height: int = 480
    hfov_deg: float = 65.0  # typical laptop / USB webcam; tune if depth feels off
    palm_length_m: float = 0.085  # wrist -> middle-finger knuckle of YOUR hand; measure it
    flip: str = "none"  # fix an inverted camera BEFORE tracking: none / horizontal / vertical / 180


@dataclass
class MappingConfig:
    # Camera frame (x right in raw image, y down, z away from camera) -> robot base frame.
    # You FACE the webcam and the robot faces the same way you do:
    #   your right -> robot +x, hand up -> robot +z, hand toward camera -> robot +y (forward)
    R_robot_from_cam: np.ndarray = field(default_factory=lambda: np.array([
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ]))
    pos_scale: float = 0.5  # robot metres per hand metre
    depth_scale: float = 0.6  # monocular depth is the noisiest axis; damp it
    axis_gain: np.ndarray = field(default_factory=lambda: np.ones(3))  # robot x/y/z, set by 'c'
    rot_scale: float = 0.6
    orient_mode: str = "full"  # "none" = hold gripper orientation; "full" = follow wrist rotation

    # Pinch (thumb tip <-> index tip, divided by palm length) -> gripper opening
    pinch_closed: float = 0.25
    pinch_open: float = 0.9
    gripper_open_is_range_max: bool = True  # flip if your gripper closes when you open your hand


# speed presets (keys 1 / 2 / 3): TCP m/s, joint rad/s, joint rad/s^2, rotation rad/s
SPEEDS = {
    1: ("SLOW", 0.05, 0.40, 1.5, 0.40),
    2: ("MEDIUM", 0.09, 0.65, 2.5, 0.65),
    3: ("NORMAL", 0.14, 0.90, 3.5, 0.90),
}


@dataclass
class SafetyConfig:
    # Workspace box in the robot base frame (metres). TCP targets are clamped into it.
    x_lim: tuple = (-0.30, 0.30)
    y_lim: tuple = (0.05, 0.40)
    z_lim: tuple = (0.04, 0.42)  # keep the gripper above the table
    max_excursion_m: float = 0.15  # never further than this from where you engaged
    max_tcp_speed: float = SPEEDS[1][1]
    max_joint_speed: float = SPEEDS[1][2]
    max_joint_accel: float = SPEEDS[1][3]
    max_rot_speed: float = SPEEDS[1][4]
    max_rot_deg: float = 45.0  # gripper never tilts more than this from where you engaged
    jump_reject_m: float = 0.06  # ignore a tracking glitch that jumps the wrist > 6 cm in one frame
    load_limit: float = 80.0  # % - a joint over this for 3 checks in a row -> stop and relax
    temp_limit: int = 65  # deg C
    max_ik_pos_error: float = 0.015  # m
    hold_after_s: float = 0.15  # no new hand data for this long -> brake and hold
    hand_lost_timeout_s: float = 0.6  # ... for this long -> release the clutch

    def set_speed(self, level: int):
        _, self.max_tcp_speed, self.max_joint_speed, self.max_joint_accel, self.max_rot_speed = SPEEDS[level]


@dataclass
class FilterConfig:
    # One-Euro filter: lower min_cutoff = steadier at rest, higher beta = less lag when moving
    min_cutoff: float = 1.5  # higher = less lag (still steady thanks to the deadband)
    beta: float = 3.0
    d_cutoff: float = 1.0
    rot_alpha: float = 0.35  # orientation smoothing per camera frame (0..1)
    pos_deadband_m: float = 0.003  # hand jitter smaller than 3 mm is ignored
    rot_deadband_deg: float = 4.0  # wrist wobble smaller than 4 deg is ignored
    engage_ramp_s: float = 0.4  # after SPACE, motion fades in over this time
    grip_alpha: float = 0.35


# Rest posture (solved with the IK): IK null-space target and the "h" home key.
# Radians, rev_motor_01..07. The URDF zero pose is upper arm vertical, forearm forward.
Q_REST = np.deg2rad([0.0, -29.0, -17.0, 32.0, 0.0, 58.0, 0.0])  # TCP ~ (0, 0.22, 0.15) m, gripper 45 deg down


def fit_rest_pose(kin, q_rest):
    """If the default rest pose is outside this arm's calibrated ranges, solve IK for the
    same gripper pose (TCP ~ (0, 0.22, 0.15) m, gripper 45 deg down) inside the ranges."""
    if np.all((q_rest >= kin.lower) & (q_rest <= kin.upper)):
        return q_rest
    T = kin.fk(q_rest)
    best = None
    rng = np.random.default_rng(0)
    for seed in rng.uniform(kin.lower, kin.upper, (60, 7)):
        q, pe, re = kin.ik(T, seed, q_rest=(kin.lower + kin.upper) / 2, rot_weight=1.0,
                           iters=200, nullspace_gain=0.02)
        if pe < 2e-3 and re < 2e-2 and kin.joint_positions(q)[:, 2].min() > -1e-3:
            margin = np.min(np.minimum(q - kin.lower, kin.upper - q))
            if best is None or margin > best[0]:
                best = (margin, q)
    if best is None:
        log.warning("could not fit the rest pose inside the calibrated ranges; using the nearest pose")
        return np.clip(q_rest, kin.lower, kin.upper)
    log.info("rest pose adapted to your ranges (deg): %s", np.round(np.rad2deg(best[1]), 1))
    return best[1]


# --------------------------------------------------------------------------- #
# hand pose -> joint targets (no I/O; unit-testable)
# --------------------------------------------------------------------------- #
class TeleopCore:
    """Two entry points:
      update_hand(hand)  - whenever the camera thread has a NEW hand measurement
      control(t)         - fixed 50 Hz: moves the commanded TCP toward the latest target
                           (speed limited), IK, joint speed + acceleration limits.
    """

    def __init__(self, kin: ElRobotKinematics, q_start: np.ndarray, mapping: MappingConfig,
                 safety: SafetyConfig, filt: FilterConfig):
        self.kin, self.map, self.safe, self.filt = kin, mapping, safety, filt
        self.q = np.array(q_start, float)
        self.qd = np.zeros_like(self.q)
        self.engaged = False
        self.homing = False
        self.grip = 1.0  # open
        self.pos_f = OneEuro(filt.min_cutoff, filt.beta, filt.d_cutoff)
        self.R_f = None
        self.p_cmd = self.R_cmd = self.R_ok = None
        self.tgt_p = self.R_goal = None
        self.last_hand_t = 0.0
        self.last_raw_p = None
        self.last_t = None
        self.status = "idle - raise your hand, press SPACE"
        self.ik_err = 0.0
        self.target = None

    # clutch -----------------------------------------------------------------
    def engage(self, hand: HandPose, t: float):
        self.pos_f.reset()
        self.h0_p = self.pos_f(hand.p_cam, hand.t)
        self.h0_R = hand.R_cam
        self.R_f = hand.R_cam
        self.p_hold = self.h0_p.copy()
        self.last_raw_p = hand.p_cam.copy()
        T = self.kin.fk(self.q)
        self.e0_p, self.e0_R = T[:3, 3].copy(), T[:3, :3].copy()
        self.p_cmd, self.R_cmd, self.R_ok = self.e0_p.copy(), self.e0_R.copy(), self.e0_R.copy()
        self.tgt_p, self.R_goal = self.e0_p.copy(), self.e0_R.copy()
        self.engaged, self.homing = True, False
        self.t_engage = t
        self.last_hand_t = t
        self.status = "ENGAGED"

    def disengage(self, why="idle"):
        self.engaged = False
        self.status = why

    def stop_now(self, q_measured):
        """Safety stop: forget motion, adopt where the arm really is."""
        self.q = np.array(q_measured, float)
        self.qd[:] = 0
        self.homing = False

    # new camera measurement -------------------------------------------------
    def update_hand(self, hand: HandPose, t: float):
        if not self.engaged:
            return
        # tracking glitch: wrist "teleported" -> ignore this measurement
        if np.linalg.norm(hand.p_cam - self.last_raw_p) > self.safe.jump_reject_m:
            self.last_raw_p = hand.p_cam.copy()
            return
        self.last_raw_p = hand.p_cam.copy()
        self.last_hand_t = t

        p = self.pos_f(hand.p_cam, hand.t)
        d = p - self.p_hold  # deadband: hold point follows only beyond 3 mm
        n = np.linalg.norm(d)
        if n > self.filt.pos_deadband_m:
            self.p_hold = self.p_hold + d * (1 - self.filt.pos_deadband_m / n)
        self.R_f = smooth_rotation(self.R_f, hand.R_cam, self.filt.rot_alpha)
        pinch_frac = np.clip((hand.pinch - self.map.pinch_closed) /
                             (self.map.pinch_open - self.map.pinch_closed), 0, 1)
        self.grip += self.filt.grip_alpha * (pinch_frac - self.grip)

        # wrist position -> TCP target (relative to engage), clamped
        d_cam = self.p_hold - self.h0_p
        d_cam[2] *= self.map.depth_scale
        d_rob = self.map.pos_scale * self.map.axis_gain * (self.map.R_robot_from_cam @ d_cam)
        n = np.linalg.norm(d_rob)
        if n > self.safe.max_excursion_m:
            d_rob *= self.safe.max_excursion_m / n
        tgt = self.e0_p + d_rob
        self.tgt_p = np.array([np.clip(tgt[0], *self.safe.x_lim), np.clip(tgt[1], *self.safe.y_lim),
                               np.clip(tgt[2], *self.safe.z_lim)])

        # wrist rotation -> TCP orientation target (relative), with deadband + cap
        if self.map.orient_mode == "full":
            Rc = self.map.R_robot_from_cam
            w = rot_log(Rc @ (self.R_f @ self.h0_R.T) @ Rc.T)
            th = np.linalg.norm(w)
            th_eff = min(max(th - np.deg2rad(self.filt.rot_deadband_deg), 0.0) * self.map.rot_scale,
                         np.deg2rad(self.safe.max_rot_deg))
            self.R_goal = (axis_angle_R(w / th, th_eff) if th > 1e-9 and th_eff > 0 else np.eye(3)) @ self.e0_R
        else:
            self.R_goal = self.e0_R

    # fixed-rate control -----------------------------------------------------
    def _move_joints(self, q_goal, dt, speed_scale=1.0):
        vmax = self.safe.max_joint_speed * speed_scale
        a = self.safe.max_joint_accel
        v_des = np.clip((q_goal - self.q) / dt, -vmax, vmax)
        v_stop = np.sqrt(2 * a * np.abs(q_goal - self.q))  # decelerate to stop at the goal
        v_des = np.clip(v_des, -v_stop, v_stop)
        self.qd = self.qd + np.clip(v_des - self.qd, -a * dt, a * dt)
        # hard cap on how fast the GRIPPER really moves (joints catching up can't exceed it)
        J, _ = self.kin.jacobian(self.q)
        v_tcp = np.linalg.norm(J[:3] @ self.qd)
        cap = self.safe.max_tcp_speed * (1.0 if speed_scale == 1.0 else 2.0)
        if v_tcp > cap:
            self.qd *= cap / v_tcp
        self.q = np.clip(self.q + self.qd * dt, self.kin.lower, self.kin.upper)

    def _brake(self, dt):
        if np.any(self.qd != 0):
            a = self.safe.max_joint_accel
            self.qd = self.qd + np.clip(-self.qd, -a * dt, a * dt)
            self.q = np.clip(self.q + self.qd * dt, self.kin.lower, self.kin.upper)

    def control(self, t: float) -> np.ndarray:
        dt = 1 / CONTROL_HZ if self.last_t is None else float(np.clip(t - self.last_t, 1e-3, 0.05))
        self.last_t = t

        if self.homing:
            self._move_joints(Q_REST, dt, speed_scale=0.6)
            if np.max(np.abs(Q_REST - self.q)) < 2e-3 and np.max(np.abs(self.qd)) < 1e-2:
                self.homing = False
                self.qd[:] = 0
                self.status = "idle (home)"
            return self.q

        if not self.engaged:
            self._brake(dt)
            return self.q

        since = t - self.last_hand_t
        if since > self.safe.hand_lost_timeout_s:
            self._brake(dt)
            self.disengage("hand lost -> released (SPACE to engage)")
            return self.q
        if since > self.safe.hold_after_s:
            self._brake(dt)  # no fresh hand data: hold, don't keep moving on stale targets
            self.status = "ENGAGED - hand not seen, holding"
            return self.q

        # ease in after engaging
        s = np.clip((t - self.t_engage) / self.filt.engage_ramp_s, 0, 1)
        ramp = s * s * (3 - 2 * s)

        # commanded TCP glides toward the target at limited speed
        goal = self.e0_p + ramp * (self.tgt_p - self.e0_p)
        step = goal - self.p_cmd
        vmax = self.safe.max_tcp_speed * dt
        n = np.linalg.norm(step)
        if n > vmax:
            step *= vmax / n
        self.p_cmd = self.p_cmd + step

        # commanded orientation turns toward the goal at limited speed
        w = rot_log(self.R_goal @ self.R_cmd.T) * ramp
        th = np.linalg.norm(w)
        lim = self.safe.max_rot_speed * dt
        if th > lim:
            w *= lim / th
            th = lim
        if th > 1e-9:
            self.R_cmd = axis_angle_R(w / th, th) @ self.R_cmd

        rot_w = 0.35 if self.map.orient_mode == "full" else 0.25
        T_t = np.eye(4)
        T_t[:3, :3], T_t[:3, 3] = self.R_cmd, self.p_cmd
        self.target = T_t
        q_new, pe, _ = self.kin.ik(T_t, self.q, q_rest=Q_REST, rot_weight=rot_w, iters=20)
        if pe > 0.004:
            # wrist can't turn that far here: keep the POSITION, stop rotating further
            T2 = T_t.copy()
            T2[:3, :3] = self.R_ok
            q2, pe2, _ = self.kin.ik(T2, self.q, q_rest=Q_REST, rot_weight=rot_w, iters=20)
            if pe2 < pe:
                q_new, pe, self.R_cmd = q2, pe2, self.R_ok.copy()
        if pe <= 0.004:
            self.R_ok = self.R_cmd.copy()
        self.ik_err = pe
        if not np.all(np.isfinite(q_new)):
            self._brake(dt)
            return self.q
        self._move_joints(q_new, dt)
        if ramp < 1:
            self.status = "ENGAGED (easing in)"
        else:
            self.status = "ENGAGED" if pe < self.safe.max_ik_pos_error else "ENGAGED - out of reach"
        return self.q


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def draw_hand(img, hand: HandPose, w: int, mirrored: bool):
    pts = hand.landmarks_px.copy()
    if mirrored:
        pts[:, 0] = w - pts[:, 0]
    pts = pts.astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), (80, 220, 80), 2)
    for p in pts:
        cv2.circle(img, tuple(p), 3, (255, 255, 255), -1)
    cv2.line(img, tuple(pts[4]), tuple(pts[8]), (0, 200, 255), 2)
    cv2.circle(img, tuple(pts[0]), 11, (255, 80, 255), 3)   # wrist = drives the gripper position
    cv2.putText(img, "wrist", (pts[0][0] + 14, pts[0][1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 255), 2)


def draw_arm_panel(kin, q, target, grip, size=(480, 720)):
    """Top view (x-y) above, side view (y-z) below. 1 px = 1.2 mm."""
    H, W = size[1], size[0]
    panel = np.full((H, W, 3), 28, np.uint8)
    P = kin.joint_positions(q)
    s = (H / 720) / 0.0012
    views = [("TOP  (x right, y forward)", (0, 1), (W // 2, int(H * 0.45)), 1),
             ("SIDE (y forward, z up)", (1, 2), (int(W * 0.12), H - 20), 0)]
    for title, (a, b), (ox, oy), top in views:
        def px(v):
            return int(ox + v[a] * s), int(oy - v[b] * s)
        y0 = 22 if top else H // 2 + 10
        cv2.putText(panel, title, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
        if not top:
            cv2.line(panel, (0, oy), (W, oy), (70, 70, 70), 1)  # table
        for i in range(len(P) - 1):
            cv2.line(panel, px(P[i]), px(P[i + 1]), (230, 180, 60), 4)
        for v in P[:-1]:
            cv2.circle(panel, px(v), 5, (240, 240, 240), -1)
        cv2.circle(panel, px(P[-1]), 7, (60, 200, 255) if grip > 0.5 else (60, 60, 255), -1)
        if target is not None:
            cv2.drawMarker(panel, px(target[:3, 3]), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
    cv2.line(panel, (0, H // 2), (W, H // 2), (60, 60, 60), 1)
    return panel


# --------------------------------------------------------------------------- #
# camera + hand tracking thread (always works on the NEWEST frame)
# --------------------------------------------------------------------------- #
class CameraThread(threading.Thread):
    def __init__(self, cam_cfg: CameraConfig, tracker: HandTracker):
        super().__init__(daemon=True)
        self.tracker = tracker
        self.flip = cam_cfg.flip
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(cam_cfg.index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(cam_cfg.index)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera {cam_cfg.index}. Try --camera 1")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue old frames (latency)
        self.lock = threading.Lock()
        self.frame = None
        self.hand = None
        self.seq = 0
        self.fps = 0.0
        self.latency_ms = 0.0
        self.running = True

    def run(self):
        n, t0 = 0, time.monotonic()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t_cap = time.monotonic()
            frame = apply_flip(frame, self.flip)
            hand = self.tracker.process(frame)
            with self.lock:
                self.frame, self.hand = frame, hand
                self.seq += 1
                self.latency_ms = (time.monotonic() - t_cap) * 1000
            n += 1
            if time.monotonic() - t0 > 1.0:
                self.fps, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()

    def latest(self):
        with self.lock:
            return self.seq, self.frame, self.hand

    def stop(self):
        self.running = False
        self.join(timeout=1.0)
        self.cap.release()


def apply_flip(frame, mode):
    if mode == "horizontal":
        return cv2.flip(frame, 1)
    if mode == "vertical":
        return cv2.flip(frame, 0)
    if mode == "180":
        return cv2.flip(frame, -1)
    return frame


def load_settings(cam_cfg: CameraConfig, mapping: MappingConfig):
    if not SETTINGS_FILE.exists():
        return False
    import json
    d = json.loads(SETTINGS_FILE.read_text())
    cam_cfg.flip = d.get("flip", cam_cfg.flip)
    if "R_robot_from_cam" in d:
        mapping.R_robot_from_cam = np.array(d["R_robot_from_cam"], float)
        mapping.axis_gain = np.array(d.get("axis_gain", [1, 1, 1]), float)
        mapping.depth_scale = d.get("depth_scale", 1.0)
    return "R_robot_from_cam" in d


def save_settings(cam_cfg: CameraConfig, mapping: MappingConfig, with_axes: bool):
    import json
    d = {"flip": cam_cfg.flip}
    if with_axes:
        d.update(R_robot_from_cam=np.round(mapping.R_robot_from_cam, 4).tolist(),
                 axis_gain=np.round(mapping.axis_gain, 3).tolist(), depth_scale=mapping.depth_scale)
    SETTINGS_FILE.write_text(json.dumps(d, indent=2))


class DirectionWizard:
    """'c' key: you show the camera which hand motion means RIGHT, UP and FORWARD for the
    gripper. Works for any camera placement, mirrored or upside-down images, and fixes the
    depth direction too. Result -> camera_settings.json."""
    STEPS = [("HOLD STILL in the middle", None),
             ("move hand RIGHT ~15 cm (gripper right), then HOLD", 0),
             ("move hand UP ~15 cm (gripper up), then HOLD", 2),
             ("move hand FORWARD ~15 cm (gripper away from robot base), then HOLD", 1)]

    def __init__(self):
        self.step = 0
        self.samples = []  # (t, p)
        self.anchor = None
        self.vec = {}
        self.t_step = time.monotonic()
        self.msg = self.STEPS[0][0]
        self.done = False
        self.failed = ""

    def feed(self, p, t):
        """p = raw wrist position (camera frame). Returns True when finished."""
        self.samples = [(ts, ps) for ts, ps in self.samples if t - ts < 0.7] + [(t, p.copy())]
        if t - self.t_step > 15:
            self.failed = "timed out - press c to try again"
            return True
        span = t - self.samples[0][0]
        pts = np.array([ps for _, ps in self.samples])
        still = span > 0.6 and np.max(np.linalg.norm(pts - pts.mean(0), axis=1)) < 0.015
        if not still:
            return False
        mean = pts.mean(0)
        if self.step == 0:
            self.anchor = mean
        else:
            v = mean - self.anchor
            if np.linalg.norm(v) < 0.05:
                return False  # hasn't moved far enough yet
            self.vec[self.STEPS[self.step][1]] = v
            self.anchor = mean
        self.step += 1
        self.samples = []
        self.t_step = t
        if self.step == len(self.STEPS):
            return True
        self.msg = self.STEPS[self.step][0]
        return False

    def result(self):
        """-> (R_robot_from_cam, axis_gain) or raises ValueError."""
        C = np.array([self.vec[i] for i in range(3)])  # rows: camera-frame motion for robot x, y, z
        mags = np.linalg.norm(C, axis=1)
        U = C / mags[:, None]
        for a, b, na in ((0, 1, "right/forward"), (0, 2, "right/up"), (1, 2, "forward/up")):
            ang = np.degrees(np.arccos(np.clip(abs(U[a] @ U[b]), 0, 1)))
            if ang < 55:
                raise ValueError(f"{na} motions were too similar ({ang:.0f} deg apart) - try again, move straighter")
        u, _, vt = np.linalg.svd(U)
        R = u @ vt  # nearest orthogonal matrix (keeps a mirror if the camera image is mirrored)
        ref = np.mean(mags[[0, 2]])  # equalise: depth is measured from hand size, scale it to match
        gain = np.clip(ref / mags, 0.5, 2.0)
        gain[1] *= 0.8  # depth is the noisiest axis: damp a little
        return R, gain


def send_goals_smooth(bus, ew, goals: dict, present: dict, max_tick_speed: int):
    """Sync-write goals with a per-servo speed matched to the step, so each servo glides
    to its next 50 Hz goal instead of dashing there at full speed."""
    vals = {}
    for sid, tick in goals.items():
        t = int(tick) % ew.TICKS
        dist = abs(ew.wrap_diff(t, present.get(sid, t)))
        spd = int(np.clip(dist * CONTROL_HZ * 3, 80, max_tick_speed))
        vals[sid] = bytes([40, t & 0xFF, t >> 8, 0, 0, spd & 0xFF, spd >> 8])
    bus.sync_write(ew.REG_ACC, vals)


# --------------------------------------------------------------------------- #
def main():
    global Q_REST
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="no robot; simulated arm drawn on screen")
    ap.add_argument("--port", help="servo adapter port (default: auto-detect)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (try 1 for a USB webcam)")
    ap.add_argument("--hand", default="right", choices=["right", "left", "any"])
    ap.add_argument("--orient", default=None, choices=["none", "full"])
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--speed", type=int, default=1, choices=[1, 2, 3], help="1 slow, 2 medium, 3 normal")
    ap.add_argument("--anchor", default="wrist", choices=["wrist", "palm"],
                    help="hand point that drives the gripper position (default: wrist)")
    ap.add_argument("--flip", choices=FLIPS, help="fix an inverted camera image (also: 'f' key)")
    ap.add_argument("--model", default=str(HERE / "hand_landmarker.task"))
    args = ap.parse_args()

    cam_cfg, mapping, safety, filt = CameraConfig(index=args.camera), MappingConfig(), SafetyConfig(), FilterConfig()
    if args.orient:
        mapping.orient_mode = args.orient
    if args.scale:
        mapping.pos_scale = args.scale
    axes_calibrated = load_settings(cam_cfg, mapping)
    if args.flip:
        cam_cfg.flip = args.flip
    speed_level = args.speed
    safety.set_speed(speed_level)

    kin = ElRobotKinematics(URDF_PATH)
    bus = jmap = ew = None
    if args.sim:
        q0 = Q_REST.copy()
    else:
        import elrobot_waveshare as ew
        from joint_map import ARM_IDS, GRIPPER_ID, JointMap
        jmap = JointMap()
        clo, chi = jmap.q_limits()
        kin.lower = np.maximum(kin.lower, clo)
        kin.upper = np.minimum(kin.upper, chi)
        if np.any(kin.lower >= kin.upper):
            raise SystemExit("Calibrated ranges don't overlap the URDF limits - redo calibrate_zero.py")
        Q_REST = fit_rest_pose(kin, Q_REST)
        bus = ew.FeetechBus(ew.open_port(args.port or ew.find_port()))
        raw = {}
        for s in ARM_IDS + [GRIPPER_ID]:
            p = bus.read_state(s)
            if p is None:
                raise SystemExit(f"servo {s} not answering - run: python elrobot_waveshare.py --scan")
            raw[s] = p["pos"]
        q0 = np.array(jmap.raw_to_q(raw))
        log.info("start joint angles (deg): %s", np.round(np.rad2deg(q0), 1))
        send_goals_smooth(bus, ew, raw, raw, 200)   # hold where it is - no jump
        bus.write(GRIPPER_ID, ew.REG_TORQUE_LIMIT,
                  bytes([ew.GRIPPER_TORQUE_LIMIT & 0xFF, ew.GRIPPER_TORQUE_LIMIT >> 8]))
        bus.set_torque(ARM_IDS + [GRIPPER_ID], True)
        present = dict(raw)

    core = TeleopCore(kin, q0, mapping, safety, filt)
    tracker = HandTracker(Path(args.model), cam_cfg.hfov_deg, cam_cfg.palm_length_m, args.hand,
                          anchor=args.anchor)
    cam = CameraThread(cam_cfg, tracker)
    cam.start()

    win = "ElRobot hand teleop"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    torque_on = True
    last_sent = {}
    strikes = {}
    safety_msg = ""
    last_seq = -1
    wizard = None
    edge_like = False
    wiz_msg = "" if axes_calibrated else "directions not calibrated yet: press c"
    cycle = 0
    period = 1.0 / CONTROL_HZ
    next_t = time.monotonic()
    try:
        while True:
            t = time.monotonic()
            seq, frame, hand = cam.latest()
            if seq != last_seq:
                last_seq = seq
                if hand is not None:
                    if wizard is not None:
                        if wizard.feed(hand.p_cam, t):
                            if wizard.failed:
                                wiz_msg = wizard.failed
                            else:
                                try:
                                    R, gain = wizard.result()
                                    mapping.R_robot_from_cam, mapping.axis_gain, mapping.depth_scale = R, gain, 1.0
                                    save_settings(cam_cfg, mapping, True)
                                    axes_calibrated = True
                                    wiz_msg = "directions saved"
                                    log.info("direction calibration saved: R=%s gain=%s",
                                             np.round(R, 2).tolist(), np.round(gain, 2).tolist())
                                except ValueError as e:
                                    wiz_msg = str(e)
                            wizard = None
                    else:
                        core.update_hand(hand, t)
            q = core.control(t)

            # ---- send to the servos every cycle (50 Hz) ----
            if bus is not None and torque_on and (core.engaged or core.homing or np.any(core.qd != 0)):
                goals = {s: v % ew.TICKS for s, v in jmap.q_to_ticks(q).items()}
                if core.engaged:
                    goals[GRIPPER_ID] = jmap.gripper_tick(core.grip, mapping.gripper_open_is_range_max) % ew.TICKS
                changed = {s: v for s, v in goals.items() if last_sent.get(s) != v}
                if changed:
                    max_ticks = int(safety.max_joint_speed * 1.5 * ew.TICKS / (2 * np.pi))
                    send_goals_smooth(bus, ew, changed, {**present, **last_sent}, max(200, max_ticks))
                    last_sent.update(changed)

            # ---- safety monitor: one servo every 5 cycles (all 8 every 0.8 s) ----
            if bus is not None and torque_on and cycle % 5 == 0:
                ids = ARM_IDS + [GRIPPER_ID]
                sid = ids[(cycle // 5) % len(ids)]
                st = bus.read_state(sid)
                if st is not None:
                    present[sid] = st["pos"]
                    bad = abs(st["load"]) > safety.load_limit or st["temp"] > safety.temp_limit
                    strikes[sid] = strikes.get(sid, 0) + 1 if bad else 0
                    if strikes[sid] >= 3:
                        strikes[sid] = 0
                        name = "gripper" if sid == GRIPPER_ID else f"J{sid}"
                        why = f"{st['temp']} C hot" if st["temp"] > safety.temp_limit else f"load {abs(st['load']):.0f}%"
                        safety_msg = f"SAFETY STOP: {name} {why}"
                        log.warning(safety_msg)
                        raw = {s: (bus.read_state(s) or {"pos": None})["pos"] for s in ids}
                        raw = {s: v for s, v in raw.items() if v is not None}
                        if all(s in raw for s in ARM_IDS):
                            core.stop_now(jmap.raw_to_q(raw))
                        send_goals_smooth(bus, ew, raw, raw, 200)
                        last_sent = dict(raw)
                        present.update(raw)
                        core.disengage(safety_msg + " - SPACE to continue")

            # ---- UI at 25 Hz ----
            if cycle % 2 == 0 and frame is not None:
                h, w = frame.shape[:2]
                view = cv2.flip(frame, 1)
                if hand is not None:
                    draw_hand(view, hand, w, mirrored=True)
                col = (0, 220, 0) if core.engaged else (0, 170, 255)
                cv2.putText(view, core.status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                if safety_msg:
                    cv2.putText(view, safety_msg, (12, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                info = (f"speed {speed_level} {SPEEDS[speed_level][0]}  scale {mapping.pos_scale:.1f}  "
                        f"orient {mapping.orient_mode}  grip {core.grip:.2f}  cam {cam.fps:.0f}fps "
                        f"{cam.latency_ms:.0f}ms" + ("  SIM" if bus is None else ("" if torque_on else "  TORQUE OFF")))
                cv2.putText(view, info, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                if wizard is not None:
                    cv2.rectangle(view, (0, h // 2 - 40), (w, h // 2 + 30), (0, 0, 0), -1)
                    cv2.putText(view, f"DIRECTION SETUP {wizard.step + 1}/4: {wizard.msg}", (10, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                elif wiz_msg:
                    cv2.putText(view, wiz_msg, (12, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                if cycle % 50 == 0:  # once a second: does the image look like an edge-filter image?
                    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    edge_like = g.mean() < 45 and (g > 180).mean() > 0.02
                if edge_like and hand is None:
                    cv2.putText(view, "EDGE FILTER? hand tracking needs a normal camera image",
                                (12, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                cv2.putText(view, f"flip: {cam_cfg.flip}  (f to change)", (w - 230, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(view, "SPACE clutch  1/2/3 speed  h home  o orient  +/- scale  f flip  c directions  t torque  q quit",
                            (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
                panel = draw_arm_panel(kin, q, core.target if core.engaged else None, core.grip, (360, h))
                cv2.imshow(win, np.hstack([view, panel]))

                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                elif k == ord(" "):
                    safety_msg = ""
                    if core.engaged:
                        core.disengage("released - SPACE to engage")
                    elif hand is not None and torque_on:
                        core.engage(hand, t)
                elif k in (ord("1"), ord("2"), ord("3")):
                    speed_level = k - ord("0")
                    safety.set_speed(speed_level)
                elif k == ord("h") and not core.engaged:
                    core.homing = True
                    core.status = "homing..."
                elif k == ord("f") and not core.engaged:
                    cam_cfg.flip = FLIPS[(FLIPS.index(cam_cfg.flip) + 1) % len(FLIPS)]
                    cam.flip = cam_cfg.flip
                    save_settings(cam_cfg, mapping, axes_calibrated)
                    wiz_msg = "flip changed - press c to redo the directions"
                elif k == ord("c") and not core.engaged:
                    wizard = DirectionWizard()
                    wiz_msg = ""
                elif k == ord("o") and not core.engaged:
                    mapping.orient_mode = "full" if mapping.orient_mode == "none" else "none"
                elif k in (ord("+"), ord("=")):
                    mapping.pos_scale = min(1.5, mapping.pos_scale + 0.1)
                elif k == ord("-"):
                    mapping.pos_scale = max(0.2, mapping.pos_scale - 0.1)
                elif k == ord("t") and bus is not None:
                    core.disengage("torque toggled")
                    core.homing = False
                    torque_on = not torque_on
                    ids = ARM_IDS + [GRIPPER_ID]
                    if torque_on:
                        raw = {s: (bus.read_state(s) or {"pos": 0})["pos"] for s in ids}
                        core.stop_now(jmap.raw_to_q(raw))
                        send_goals_smooth(bus, ew, raw, raw, 200)
                        last_sent = dict(raw)
                        present.update(raw)
                    bus.set_torque(ids, torque_on)

            cycle += 1
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()  # fell behind: don't try to catch up
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        if bus is not None:
            bus.ser.close()


if __name__ == "__main__":
    main()
