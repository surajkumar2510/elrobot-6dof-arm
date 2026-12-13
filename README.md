# 7-DOF Robotic Arm (ElRobot): Kinematics, Hand-Tracking Teleoperation and Wrist Depth Camera

<img src="arm-with-d405.jpg" alt="Assembled ElRobot arm with a RealSense D405 wrist camera" width="420" align="right">

An open-source [ElRobot](https://github.com/norma-core/norma-core/tree/main/hardware/elrobot) arm that I
3D-printed, assembled and wired myself, then brought up with my own Python control stack:
servo bring-up and calibration, forward/inverse kinematics from the URDF, real-time
**hand-tracking teleoperation** from a webcam, and a **RealSense D405 wrist camera** with
hand-eye calibration for vision-based pick-and-place.

<br clear="right">

## Highlights

- **7-DOF arm + gripper** on 8 Feetech ST3215 serial-bus servos, controlled directly from Python
- **Forward / inverse kinematics** from the URDF: damped-least-squares IK using the redundant
  7th joint, solving a target in about 2 ms
- **Webcam hand teleoperation** (OpenCV + MediaPipe): wrist position and rotation drive the
  gripper pose, thumb–index pinch opens and closes the gripper
- **Real-time, safety-first control loop** at 50 Hz, decoupled from the camera, with speed,
  acceleration, workspace, overload and temperature limits
- **RealSense D405 wrist camera** on a modified mount, with ChArUco **hand-eye calibration**

## Hardware

| Part | Details |
|---|---|
| Arm | ElRobot follower, 7 joints + gripper, fully 3D-printed (PLA) |
| Actuators | 8 × Feetech ST3215 (12 V, 30 kg·cm), daisy-chained on one serial bus, IDs 1–8 |
| Driver | Waveshare Bus Servo Adapter (A), USB to the PC |
| Power | 12 V supply into the driver's DC jack |
| Wrist camera | Intel RealSense D405 (RGB + depth, 7–50 cm range), USB 3 |
| Camera mount | ElRobot's 27 mm gripper camera mount, modified with a solid plate and holes for the D405 |

<p align="center">
  <img src="d405_mount_check.png" alt="Modified camera mount with the D405 envelope" width="720"><br>
  <em>Modified mount (blue) with the D405 envelope (grey); the gripper interface is unchanged from the original.</em>
</p>

## Software

Everything is plain Python on top of a small Feetech protocol driver (only `pyserial` for the
servos), so it runs without ROS or the vendor GUI.

### 1. Servo bring-up and calibration

- **Bus diagnostics** (`diagnose.py`): scans every ID and baud rate and detects ID collisions.
  All new servos ship as ID 1, so I assigned IDs 1–8 one servo at a time.
- **Joint test and checks** (`joint_test.py`, `simple_move.py`, `check_joints.py`): drive single
  joints and sweep each joint ±10° with a table of actual motion and peak load.
- **Joint-range calibration** (`elrobot_waveshare.py --calibrate`): records each joint's safe range,
  including ranges that wrap through the encoder's 0/4095 point.
- **Zero-pose calibration** (`calibrate_zero.py`): links servo ticks to URDF joint angles by holding
  the arm in the URDF zero pose and checking each joint's direction.

<p align="center">
  <img src="zero_pose.png" alt="URDF zero pose" width="820"><br>
  <em>Zero pose used for calibration, rendered from the URDF meshes.</em>
</p>

<p align="center">
  <img src="nudge_directions.png" alt="Positive direction of each joint" width="820"><br>
  <em>Positive direction of each joint, used to verify each joint's direction during calibration.</em>
</p>

### 2. Kinematics

- **Forward kinematics** parsed directly from the URDF, with the tool point at the pinch point
  between the jaw tips (measured from the jaw meshes)
- **Inverse kinematics:** damped least squares with joint limits; the arm's redundant 7th degree
  of freedom is used to stay near a comfortable posture
- Verified against finite-difference Jacobians and hundreds of random reachable poses
  (sub-millimetre in simulation)

### 3. Keyboard control and homing

- `elrobot_waveshare.py`: jog every joint from the keyboard, preset motions (wave, nod, look
  around), and teach-and-replay waypoints by moving the arm by hand
- `go_home.py`: smooth minimum-jerk motion to the zero pose, with a closed-loop final correction,
  load monitoring, and a folded **rest** pose for powering down

<p align="center">
  <img src="home_pose.png" alt="Home and rest poses" width="720"><br>
  <em>HOME (blue, zero pose) and REST (faint green, folded pose for powering down).</em>
</p>

### 4. Hand-tracking teleoperation (`hand_teleop.py`)

A webcam replaces the usual leader arm:

- **MediaPipe** hand landmarks are turned into a metric 3D wrist position (depth from apparent
  palm size) and a palm orientation.
- **Clutch control:** press SPACE to engage; after that the gripper copies how your wrist moves
  and turns relative to that moment. Pinching thumb and index closes the gripper.
- **Camera-agnostic setup:** an image-flip setting and a 4-step direction calibration
  (show right, up and forward with your hand) adapt the mapping to any camera placement.
- **Low latency:** camera tracking runs in its own thread on the newest frame only; the robot
  runs on a fixed **50 Hz** loop, so motion is continuous instead of jumping frame to frame.
- **Safety:**
  - speed presets (5 / 9 / 14 cm/s) with acceleration limits and a smooth ease-in
  - a 15 cm limit from where you engaged, and a workspace floor above the table
  - jitter deadbands and tracking-glitch rejection
  - smooth braking when the hand is lost
  - automatic stop if a servo goes over 80 % load or 65 °C

A `--sim` mode draws a simulated arm next to the camera view for testing without hardware.

### 5. Wrist camera and hand-eye calibration (`hand_eye_calibrate.py`)

- D405 colour stream at 1280×720 with the camera's factory intrinsics
- ChArUco board (printable PDF included, measured after printing for exact scale)
- Capture loop: lock the arm in a pose, capture image + joint angles, repeat over varied poses
- Solves with all five OpenCV hand-eye methods and keeps the one where the fixed board appears
  most stationary in the robot base frame; saves the camera-to-gripper transform for
  vision-based grasping

## Repository structure

```
elrobot_waveshare.py    servo driver, joint-range calibration, keyboard control
diagnose.py             bus scan, ID collision check, set servo IDs
joint_test.py           move one servo with the keyboard
simple_move.py          smooth automatic swing of one servo
check_joints.py         ±10° check of every joint with a motion/load report
calibrate_zero.py       zero pose + joint direction calibration
joint_map.py            joint angle <-> servo tick conversion
kinematics.py           URDF forward/inverse kinematics
go_home.py              smooth homing and power-down pose
hand_tracker.py         MediaPipe hand pose + filtering
hand_teleop.py          webcam hand-tracking teleoperation
hand_eye_calibrate.py   D405 eye-in-hand calibration
charuco_board_A4.pdf    calibration board to print
urdf/                   ElRobot follower URDF
```

## Getting started

```bash
pip install -r requirements.txt            # pyserial, numpy, opencv, mediapipe, pyrealsense2

python diagnose.py                         # check all 8 servos answer
python elrobot_waveshare.py --calibrate    # record joint ranges (once)
python calibrate_zero.py                   # zero pose + joint directions (once)
python go_home.py                          # move to HOME
python hand_teleop.py --sim                # try hand tracking with a simulated arm
python hand_teleop.py                      # hand-tracking teleoperation
python hand_eye_calibrate.py --square-mm <measured> --marker-mm <measured>
```

## Next

- **Vision pick-and-place:** object detection on the D405 image + depth, converted to grasp
  targets through the hand-eye transform and IK
- **VLA policy:** record hand-teleop demonstrations and fine-tune a vision-language-action model
  (SmolVLA) for pick-and-place
- **Comparison:** human teleoperation vs scripted vision pipeline vs learned VLA on the same arm
  and task (success rate, cycle time, placement error, generalisation)
- VR teleoperation

## Tools

Python · NumPy · OpenCV · MediaPipe · Intel RealSense SDK · Feetech ST3215 · URDF kinematics · 3D printing

## Credits

Arm hardware, URDF and meshes: [ElRobot by NormaCore](https://github.com/norma-core/norma-core/tree/main/hardware/elrobot).
The control software in this repository was written for this build, on top of that design.
