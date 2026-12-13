"""Eye-in-hand calibration for the D405 on the ElRobot gripper.

Finds T_gripper_camera: where the camera sits on the gripper (Gripper_Base link frame of
the URDF). Needed to turn a detection in the camera image into a robot target:
    p_base = FK(q) @ T_gripper_camera @ p_camera

    pip install pyrealsense2 opencv-contrib-python numpy
    python hand_eye_calibrate.py --square-mm 30 --marker-mm 22    # measure YOUR printout!
    python hand_eye_calibrate.py --solve-only                     # re-solve saved samples

Board: print charuco_board_A4.pdf at 100 % ("actual size"), glue it FLAT on something stiff,
measure one black square with calipers and pass that as --square-mm (marker = inner square).
Fix the board on the table: it must NOT move during the whole calibration.

Keys (click the camera window first):
    l       lock / unlock the arm. Unlocked = torque off on J1-J7: HOLD THE ARM and pose it.
            Locked = it holds that pose by itself.
    SPACE   capture a sample (arm locked, board detected = green)
    u       undo last sample
    c       solve now (needs >= 12 samples; 15-20 is better)
    q       quit (the arm is locked in place first, so it won't drop)

Good samples: board fully visible and sharp, 15-30 cm from the camera, and the gripper
TILTED and ROTATED differently in every pose (at least ~30 deg between the most different
poses, around more than one axis). Translation-only poses make the result useless.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
SAMPLES_DIR = HERE / "hand_eye_samples"
SAMPLES_FILE = SAMPLES_DIR / "samples.jsonl"
RESULT_FILE = HERE / "hand_eye.json"
URDF = HERE / "urdf" / "elrobot_follower.urdf"
ARM_IDS = [1, 2, 3, 4, 5, 6, 7]

METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


# --------------------------------------------------------------------------- #
# board
# --------------------------------------------------------------------------- #
def make_board(square_m, marker_m, cols=5, rows=7):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((cols, rows), square_m, marker_m, d)
    return board, cv2.aruco.CharucoDetector(board)


def board_pose(img, board, detector, K, dist, min_corners=8):
    """-> (T_cam_board 4x4, n_corners, charuco_corners, ids) or (None, n, ...)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cc, ci, _, _ = detector.detectBoard(gray)
    if cc is None or ci is None or len(cc) != len(ci):
        return None, 0, None, None
    n = len(ci)
    if n < min_corners:
        return None, n, cc, ci
    obj, imgp = board.matchImagePoints(cc, ci)
    ok, rvec, tvec = cv2.solvePnP(obj, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, n, cc, ci
    rvec, tvec = cv2.solvePnPRefineLM(obj, imgp, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, axis=1))))
    if err > 2.0:  # pixels: bad detection (blur, partial board)
        return None, n, cc, ci
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, n, cc, ci


# --------------------------------------------------------------------------- #
# solve
# --------------------------------------------------------------------------- #
def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def mean_rotation(Rs):
    u, _, vt = np.linalg.svd(sum(Rs))
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def solve(samples):
    """samples: list of dicts with T_base_gripper, T_cam_board (4x4 lists).
    Tries every OpenCV method; scores each by how STILL the board appears in the robot
    base frame (it is fixed on the table, so a perfect calibration gives one pose)."""
    Tbg = [np.array(s["T_base_gripper"]) for s in samples]
    Tcb = [np.array(s["T_cam_board"]) for s in samples]
    Rg = [T[:3, :3] for T in Tbg]
    tg = [T[:3, 3] for T in Tbg]
    Rc = [T[:3, :3] for T in Tcb]
    tc = [T[:3, 3] for T in Tcb]
    results = []
    for name, flag in METHODS.items():
        try:
            R, t = cv2.calibrateHandEye(Rg, tg, Rc, tc, method=flag)
        except cv2.error:
            continue
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R, t.ravel()
        boards = [Tbg[i] @ X @ Tcb[i] for i in range(len(samples))]
        P = np.array([B[:3, 3] for B in boards])
        Rm = mean_rotation([B[:3, :3] for B in boards])
        t_err = np.linalg.norm(P - P.mean(0), axis=1) * 1000
        r_err = np.array([rot_angle_deg(B[:3, :3] @ Rm.T) for B in boards])
        results.append(dict(method=name, T=X, t_rms_mm=float(np.sqrt(np.mean(t_err ** 2))),
                            t_max_mm=float(t_err.max()), r_rms_deg=float(np.sqrt(np.mean(r_err ** 2))),
                            per_sample_mm=t_err))
    results.sort(key=lambda r: r["t_rms_mm"] + 2.0 * r["r_rms_deg"])
    return results


def pose_diversity_deg(samples):
    Rs = [np.array(s["T_base_gripper"])[:3, :3] for s in samples]
    best = 0.0
    for i in range(len(Rs)):
        for j in range(i + 1, len(Rs)):
            best = max(best, rot_angle_deg(Rs[i].T @ Rs[j]))
    return best


def report(results, samples, kin_tcp):
    best = results[0]
    X = best["T"]
    print("\n================ HAND-EYE RESULT ================")
    print(f"samples: {len(samples)}   largest rotation between poses: {pose_diversity_deg(samples):.0f} deg")
    print(f"{'method':11s} {'board spread rms':>17s} {'max':>8s} {'rot rms':>9s}")
    for r in results:
        print(f"{r['method']:11s} {r['t_rms_mm']:14.1f} mm {r['t_max_mm']:6.1f} mm {r['r_rms_deg']:7.2f} deg")
    t = X[:3, 3] * 1000
    rpy = np.degrees(cv2.RQDecomp3x3(X[:3, :3])[0])
    print(f"\nbest: {best['method']}")
    print(f"camera position in gripper frame: x {t[0]:+.1f}  y {t[1]:+.1f}  z {t[2]:+.1f} mm")
    print(f"camera rotation (x,y,z euler):    {rpy[0]:+.1f}  {rpy[1]:+.1f}  {rpy[2]:+.1f} deg")
    d_tcp = np.linalg.norm(t / 1000 - kin_tcp) * 1000
    print(f"camera optical centre is {d_tcp:.0f} mm from the gripper's pinch point")
    worst = np.argsort(-best["per_sample_mm"])[:3]
    print("worst samples (consider deleting and re-capturing):",
          ", ".join(f"#{i} {best['per_sample_mm'][i]:.1f} mm" for i in worst))
    q = best["t_rms_mm"]
    verdict = ("GOOD" if q < 4 else "OK for grasping larger objects" if q < 8
               else "POOR - add more varied poses, check the board is flat/fixed, re-check calibrate_zero")
    print(f"quality: {verdict}")
    print("=================================================\n")
    return best


def save_result(best, n):
    RESULT_FILE.write_text(json.dumps({
        "T_gripper_camera": np.round(best["T"], 6).tolist(),
        "frame": "Gripper_Base link of urdf/elrobot_follower.urdf (FK with tcp_offset = 0); metres",
        "use": "p_base = FK_gripper(q) @ T_gripper_camera @ p_camera",
        "method": best["method"], "samples": n,
        "board_spread_rms_mm": round(best["t_rms_mm"], 2), "rot_rms_deg": round(best["r_rms_deg"], 3),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=2))
    print(f"saved {RESULT_FILE.name}")


def load_samples():
    if not SAMPLES_FILE.exists():
        return []
    return [json.loads(line) for line in SAMPLES_FILE.read_text().splitlines() if line.strip()]


def write_samples(samples):
    SAMPLES_DIR.mkdir(exist_ok=True)
    SAMPLES_FILE.write_text("".join(json.dumps(s) + "\n" for s in samples))


# --------------------------------------------------------------------------- #
# camera
# --------------------------------------------------------------------------- #
def start_camera(rs):
    """Find the RealSense, report its USB link, and start the best colour mode it offers."""
    devs = rs.context().query_devices()
    if len(devs) == 0:
        raise SystemExit("No RealSense camera found. Check: USB-C cable seated at both ends, a DATA cable, "
                         "and close RealSense Viewer (only one program can use the camera).")
    dev = devs[0]
    name = dev.get_info(rs.camera_info.name)
    usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
    serial = dev.get_info(rs.camera_info.serial_number)
    print(f"camera: {name}  serial {serial}  USB {usb}")
    if usb.startswith("2"):
        print("  WARNING: USB 2 link - use a USB 3 port (blue / SS) and a USB 3 cable for full resolution.")
    # every colour mode the camera offers
    modes = set()
    for s in dev.query_sensors():
        for p in s.get_stream_profiles():
            if p.stream_type() == rs.stream.color and p.format() == rs.format.bgr8:
                v = p.as_video_stream_profile()
                modes.add((v.width(), v.height(), p.fps()))
    if not modes:
        raise SystemExit("camera offers no BGR colour stream - update the camera firmware in RealSense Viewer")
    wanted = [(1280, 720, 30), (1280, 720, 15), (848, 480, 30), (640, 480, 30), (640, 480, 15)]
    choice = next((m for m in wanted if m in modes), max(modes, key=lambda m: (m[0] * m[1], m[2])))
    print(f"  colour mode: {choice[0]}x{choice[1]} @ {choice[2]} fps")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, choice[0], choice[1], rs.format.bgr8, choice[2])
    try:
        prof = pipe.start(cfg)
    except RuntimeError as e:
        raise SystemExit(f"could not start the camera: {e}\n"
                         "Unplug/replug the D405, close RealSense Viewer, and try again.")
    return pipe, prof


# --------------------------------------------------------------------------- #
# capture session
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-mm", type=float, default=30.0, help="MEASURED black square size of your printout")
    ap.add_argument("--marker-mm", type=float, default=22.0, help="MEASURED marker size of your printout")
    ap.add_argument("--port")
    ap.add_argument("--solve-only", action="store_true", help="solve the samples already saved")
    ap.add_argument("--new", action="store_true", help="start over (delete saved samples)")
    a = ap.parse_args()

    from kinematics import ElRobotKinematics
    kin = ElRobotKinematics(URDF)
    tcp = kin.tcp_offset.copy()
    kin.tcp_offset = np.zeros(3)  # calibrate against the Gripper_Base frame

    samples = [] if a.new else load_samples()
    if a.solve_only:
        if len(samples) < 6:
            raise SystemExit(f"only {len(samples)} samples saved")
        save_result(report(solve(samples), samples, tcp), len(samples))
        return

    import pyrealsense2 as rs
    import elrobot_waveshare as ew
    from joint_map import JointMap

    board, detector = make_board(a.square_mm / 1000, a.marker_mm / 1000)
    jmap = JointMap()
    bus = ew.FeetechBus(ew.open_port(a.port or ew.find_port()))

    pipe, prof = start_camera(rs)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
    dist = np.array(intr.coeffs[:5], float)
    print(f"D405 colour intrinsics: fx {intr.fx:.1f} fy {intr.fy:.1f} cx {intr.ppx:.1f} cy {intr.ppy:.1f}")

    def read_q():
        qs = []
        for _ in range(3):
            raw = {}
            for s in ARM_IDS:
                st = bus.read_state(s)
                if st is None:
                    return None
                raw[s] = st["pos"]
            qs.append(jmap.raw_to_q(raw))
            time.sleep(0.02)
        qs = np.array(qs)
        if np.max(np.ptp(qs, axis=0)) > np.radians(0.5):
            return None  # arm still moving
        return qs.mean(0)

    def lock(on):
        if on:
            raw = {s: bus.read_state(s)["pos"] for s in ARM_IDS}
            bus.set_goals(raw)
        bus.set_torque(ARM_IDS, on)

    locked = False
    lock(False)
    print("\nTorque OFF on J1-J7: hold the arm. Pose it, press 'l' to lock, SPACE to capture.\n")
    SAMPLES_DIR.mkdir(exist_ok=True)
    win = "hand-eye calibration (D405)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    msg = f"{len(samples)} samples loaded" if samples else "pose the arm, l = lock"
    try:
        while True:
            frames = pipe.wait_for_frames()
            img = np.asanyarray(frames.get_color_frame().get_data())
            T_cb, n, cc, ci = board_pose(img, board, detector, K, dist)
            view = img.copy()
            if cc is not None and len(cc):
                dot = (0, 255, 0) if T_cb is not None else (0, 0, 255)
                for p in np.asarray(cc).reshape(-1, 2):
                    cv2.circle(view, (int(p[0]), int(p[1])), 6, dot, 2)
            if T_cb is not None:
                cv2.drawFrameAxes(view, K, dist, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], 0.05)
            div = pose_diversity_deg(samples) if len(samples) > 1 else 0.0
            col = (0, 220, 0) if T_cb is not None else (0, 0, 255)
            cv2.putText(view, f"board: {'OK' if T_cb is not None else 'not found'} ({n} corners)"
                        + (f"  {T_cb[2, 3] * 100:.0f} cm" if T_cb is not None else ""),
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            cv2.putText(view, f"arm: {'LOCKED' if locked else 'FREE - hold it'}   samples: {len(samples)}"
                        f"   pose spread: {div:.0f} deg (aim > 30)", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.putText(view, "l lock/unlock   SPACE capture   u undo   c solve   q quit", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(view, msg, (20, view.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(win, view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("l"):
                locked = not locked
                lock(locked)
                msg = "locked - SPACE to capture" if locked else "free - HOLD THE ARM and pose it"
            elif k == ord(" "):
                if not locked:
                    msg = "lock the arm first (l)"
                elif T_cb is None:
                    msg = "board not detected - can't capture"
                else:
                    q = read_q()
                    if q is None:
                        msg = "arm still moving / no servo reply - try again"
                        continue
                    T_bg = kin.fk(q)
                    i = len(samples)
                    cv2.imwrite(str(SAMPLES_DIR / f"{i:03d}.png"), img)
                    samples.append({"q": q.tolist(), "T_base_gripper": T_bg.tolist(), "T_cam_board": T_cb.tolist(),
                                    "square_mm": a.square_mm, "image": f"{i:03d}.png"})
                    write_samples(samples)
                    msg = f"sample {i} saved - unlock (l), move to a DIFFERENT angle, lock, capture"
            elif k == ord("u") and samples:
                samples.pop()
                write_samples(samples)
                msg = f"removed last sample ({len(samples)} left)"
            elif k == ord("c"):
                if len(samples) < 12:
                    msg = f"need >= 12 samples (have {len(samples)})"
                else:
                    best = report(solve(samples), samples, tcp)
                    save_result(best, len(samples))
                    msg = f"solved: {best['method']} board spread {best['t_rms_mm']:.1f} mm - see terminal"
    finally:
        try:
            lock(True)  # never leave the arm limp
            print("arm locked in place.")
        except Exception:
            pass
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
