"""Webcam hand -> metric 6-DOF hand pose + pinch, using MediaPipe Tasks HandLandmarker.

(MediaPipe >= 0.10.30 removed the old `mp.solutions.hands` API, so this uses the
Tasks API and needs the `hand_landmarker.task` model file; see README.)

Position: pinhole back-projection of the palm centre, with depth from the
apparent palm length in pixels (Z = f * L_palm / L_px). That is monocular and
noisy in Z, but good to ~1 cm in X/Y at arm's length.

Orientation: a palm frame built from MediaPipe *world* landmarks (metric, hand
centred, camera-aligned axes):
    x = index knuckle - pinky knuckle      (across the palm)
    y = middle knuckle - wrist             (along the palm, toward the fingers)
    z = x cross y                          (palm normal)
"""

from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20),
]


@dataclass
class HandPose:
    p_cam: np.ndarray  # palm centre in camera frame, metres
    R_cam: np.ndarray  # palm frame orientation in camera frame
    pinch: float  # thumb-index distance / palm length (dimensionless)
    landmarks_px: np.ndarray  # (21, 2) pixel coords in the RAW image, for drawing
    handedness: str
    t: float


def ensure_model(path: Path) -> Path:
    if not path.exists():
        print(f"Downloading hand landmarker model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    def __init__(self, model_path: Path, hfov_deg: float, palm_length_m: float,
                 which_hand: str = "any", raw_image_is_mirrored: bool = False, anchor: str = "wrist"):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.hfov = math.radians(hfov_deg)
        self.palm_len = palm_length_m
        self.which_hand = which_hand.lower()
        self.anchor = anchor  # "wrist" (landmark 0) or "palm" (palm centre) drives the TCP position
        # MediaPipe's handedness label assumes a mirrored (selfie) image. We feed the
        # raw camera image, so labels come out swapped unless the camera already mirrors.
        self.swap_labels = not raw_image_is_mirrored
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray) -> HandPose | None:
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1].copy()
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        res = self.landmarker.detect_for_video(img, ts)
        if not res.hand_landmarks:
            return None

        pick = None
        for i, cats in enumerate(res.handedness):
            label = cats[0].category_name.lower()
            if self.swap_labels:
                label = {"left": "right", "right": "left"}.get(label, label)
            if self.which_hand in ("any", label):
                pick = (i, label)
                break
        if pick is None:
            return None
        i, label = pick

        lm = np.array([[p.x * w, p.y * h] for p in res.hand_landmarks[i]])
        wl = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[i]])

        # ---- metric position via pinhole model ----
        f = (w / 2) / math.tan(self.hfov / 2)
        cx, cy = w / 2, h / 2
        palm_px = np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST])
        # use world-landmark palm length ratio to be robust to the palm tilting away
        palm_world = np.linalg.norm(wl[MIDDLE_MCP] - wl[WRIST])
        palm_proj_world = np.linalg.norm((wl[MIDDLE_MCP] - wl[WRIST])[:2])
        foreshorten = palm_proj_world / max(palm_world, 1e-6)
        Z = f * self.palm_len * max(foreshorten, 0.3) / max(palm_px, 1.0)
        if self.anchor == "wrist":
            centre_px = lm[WRIST]
        else:
            centre_px = (lm[WRIST] + lm[INDEX_MCP] + lm[MIDDLE_MCP] + lm[PINKY_MCP]) / 4
        X = (centre_px[0] - cx) * Z / f
        Y = (centre_px[1] - cy) * Z / f
        p_cam = np.array([X, Y, Z])

        # ---- orientation from world landmarks ----
        x = wl[INDEX_MCP] - wl[PINKY_MCP]
        y = wl[MIDDLE_MCP] - wl[WRIST]
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        R_cam = np.column_stack([x, y, z])

        pinch = np.linalg.norm(wl[THUMB_TIP] - wl[INDEX_TIP]) / max(palm_world, 1e-6)
        return HandPose(p_cam, R_cam, float(pinch), lm, label, time.monotonic())


# --------------------------------------------------------------------------- #
# filters
# --------------------------------------------------------------------------- #
class OneEuro:
    """Vector One-Euro filter (Casiez, Roussel, Vogel, CHI 2012)."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


def smooth_rotation(R_prev, R_new, alpha):
    """Geodesic exponential smoothing on SO(3)."""
    from kinematics import axis_angle_R, rot_log
    if R_prev is None:
        return R_new
    w = rot_log(R_new @ R_prev.T)
    th = np.linalg.norm(w)
    if th < 1e-9:
        return R_new
    return axis_angle_R(w / th, alpha * th) @ R_prev
