#!/usr/bin/env python3
"""
ElRobot keyboard control (8 x Feetech ST3215: IDs 1-7 = arm joints, ID 8 = gripper).

DIRECT version: Waveshare Bus Servo Adapter (A) plugged straight into the PC by USB.
No ESP32, nothing to flash. Only dependency: pyserial.

Setup: jumper cap on B (USB mode), USB-C data cable adapter -> PC, 12 V supply in the
adapter's DC jack. If Windows shows an unknown device, install the WCH CH343 driver.
The port is auto-detected; pass --port COMx if it picks the wrong one.

    pip install pyserial
    python elrobot_waveshare.py --scan         # should print [1, 2, ..., 8]
    python elrobot_waveshare.py --calibrate    # once: record each joint's range + home
    python elrobot_waveshare.py                # drive it
    python elrobot_waveshare.py --sim          # try the keys with a fake robot

Linux: --port /dev/ttyUSB0 (or /dev/ttyACM0). macOS: /dev/cu.usbserial-XXXX.

KEYS (lowercase = small step, UPPERCASE / Shift = 4x step; hold a key to keep moving)
  q / a   J1 base rotate          w / s   J2 shoulder
  e / d   J3 upper arm            r / f   J4 elbow
  t / g   J5 forearm roll         y / h   J6 wrist pitch
  u / j   J7 wrist roll           o / l   gripper open / close
  [ / ]   step size smaller / bigger
  space   torque OFF/ON  (OFF = limp: HOLD THE ARM; move it by hand to teach poses)
  m       save current pose as a waypoint      n   clear waypoints
  b       save current pose as HOME            z   go HOME (smooth)
  1 wave   2 nod   3 look around   4 gripper open/close   5 wrist twist
  6 dance  7 play waypoints once   8 play waypoints in a loop
  Esc     stop the current movement            x   quit (arm keeps holding its pose)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# Robot description
# --------------------------------------------------------------------------- #
JOINTS = [  # (servo id, name, + key, - key)
    (1, "J1 base", "q", "a"),
    (2, "J2 shoulder", "w", "s"),
    (3, "J3 upper arm", "e", "d"),
    (4, "J4 elbow", "r", "f"),
    (5, "J5 fore roll", "t", "g"),
    (6, "J6 wrist pitch", "y", "h"),
    (7, "J7 wrist roll", "u", "j"),
    (8, "gripper", "o", "l"),
]
IDS = [j[0] for j in JOINTS]
GRIPPER_ID = 8
LIMITS_FILE = Path(__file__).with_name("elrobot_limits.json")  # shared with elrobot_keyboard.py

TICKS = 4096                 # ST3215 encoder ticks per turn
MARGIN = 40                  # stay this many ticks (~3.5 deg) inside the calibrated range
STEPS = [5, 10, 20, 40, 80]  # jog step sizes (ticks per key event)
CONTROL_HZ = 50
SERVO_SPEED = 2400           # ticks/s max; software trajectories do the smoothing
SERVO_ACC = 40
GRIPPER_TORQUE_LIMIT = 500   # 0..1000; 50% so the gripper can't crush things / stall hard
NO_LIMITS_SPAN = 400         # with --no-limits: allow only +-400 ticks (~35 deg) from start

# ST3215 / STS register map
REG_TORQUE_ENABLE = 0x28
REG_ACC = 0x29
REG_GOAL_POSITION = 0x2A
REG_TORQUE_LIMIT = 0x30
REG_PRESENT_POSITION = 0x38  # block read from here: pos(2) speed(2) load(2) volt(1) temp(1)
INST_PING, INST_READ, INST_WRITE, INST_SYNC_WRITE = 0x01, 0x02, 0x03, 0x83
BROADCAST = 0xFE


# --------------------------------------------------------------------------- #
# Feetech protocol over a serial port
# --------------------------------------------------------------------------- #
class FeetechBus:
    def __init__(self, ser):
        self.ser = ser

    @staticmethod
    def packet(sid: int, instr: int, params: bytes = b"") -> bytes:
        length = len(params) + 2
        chk = (~(sid + length + instr + sum(params))) & 0xFF
        return bytes([0xFF, 0xFF, sid, length, instr]) + params + bytes([chk])

    def _read_status(self, sid: int, timeout=0.03) -> bytes | None:
        """Read one status packet from servo `sid`; returns its params or None."""
        deadline = time.monotonic() + timeout
        buf = b""
        while time.monotonic() < deadline:
            buf += self.ser.read(self.ser.in_waiting or 1)
            while len(buf) >= 6:
                i = buf.find(b"\xff\xff")
                if i < 0:
                    buf = buf[-1:]
                    break
                buf = buf[i:]
                if len(buf) < 4:
                    break
                if buf[2] == 0xFF:  # three FFs in a row: drop one
                    buf = buf[1:]
                    continue
                length = buf[3]
                if len(buf) < 4 + length:
                    break
                pkt, buf = buf[:4 + length], buf[4 + length:]
                if (~sum(pkt[2:-1])) & 0xFF != pkt[-1]:
                    continue  # bad checksum
                if pkt[2] == sid:
                    return pkt[5:-1]
        return None

    def _txrx(self, sid, instr, params=b"", reply=True):
        self.ser.reset_input_buffer()
        self.ser.write(self.packet(sid, instr, params))
        return self._read_status(sid) if reply else None

    def ping(self, sid) -> bool:
        return self._txrx(sid, INST_PING) is not None

    def read(self, sid, addr, n) -> bytes | None:
        r = self._txrx(sid, INST_READ, bytes([addr, n]))
        return r if r is not None and len(r) == n else None

    def write(self, sid, addr, data: bytes):
        self._txrx(sid, INST_WRITE, bytes([addr]) + data)

    def sync_write(self, addr, values: dict[int, bytes]):
        if not values:
            return
        n = len(next(iter(values.values())))
        params = bytes([addr, n]) + b"".join(bytes([sid]) + v for sid, v in values.items())
        self.ser.write(self.packet(BROADCAST, INST_SYNC_WRITE, params))

    # ---- convenience ----
    def read_state(self, sid):
        """-> dict(pos, load%, volt, temp) or None."""
        r = self.read(sid, REG_PRESENT_POSITION, 8)
        if r is None:
            return None
        raw = r[0] | r[1] << 8
        pos = (TICKS - (raw & 0x0FFF)) % TICKS if raw & 0x8000 else raw & 0x0FFF
        load_raw = r[4] | r[5] << 8
        load = (load_raw & 0x3FF) / 10.0 * (-1 if load_raw & 0x400 else 1)
        return {"pos": pos, "load": load, "volt": r[6] / 10.0, "temp": r[7]}

    def set_torque(self, ids, on: bool):
        self.sync_write(REG_TORQUE_ENABLE, {i: bytes([1 if on else 0]) for i in ids})

    def set_goals(self, goals: dict[int, int]):
        # ACC(1) GOAL_POS(2) GOAL_TIME(2)=0 GOAL_SPEED(2) in one sync write
        vals = {}
        for sid, tick in goals.items():
            t = int(tick) % TICKS
            vals[sid] = bytes([SERVO_ACC, t & 0xFF, t >> 8, 0, 0, SERVO_SPEED & 0xFF, SERVO_SPEED >> 8])
        self.sync_write(REG_ACC, vals)


# --------------------------------------------------------------------------- #
# Fake serial port with 8 simulated servos (for --sim and tests)
# --------------------------------------------------------------------------- #
class SimSerial:
    def __init__(self):
        self.pos = {i: 2048 + 37 * i for i in IDS}
        self.goal = dict(self.pos)
        self.torque = {i: 0 for i in IDS}
        self.out = b""
        self.in_waiting = 0
        self._t = time.monotonic()

    def _physics(self):
        now = time.monotonic()
        dt, self._t = now - self._t, now
        for i in IDS:
            if self.torque[i]:
                d = ((self.goal[i] - self.pos[i] + 2048) % TICKS) - 2048
                step = max(-SERVO_SPEED * dt, min(SERVO_SPEED * dt, d))
                self.pos[i] = int(round(self.pos[i] + step)) % TICKS

    def write(self, data: bytes):
        self._physics()
        sid, instr, p = data[2], data[4], data[5:-1]
        if instr == INST_SYNC_WRITE:
            addr, n, body = p[0], p[1], p[2:]
            for k in range(0, len(body), n + 1):
                self._mem_write(body[k], addr, body[k + 1:k + 1 + n])
        elif sid in self.pos:
            if instr == INST_PING:
                self._reply(sid, b"")
            elif instr == INST_READ and p[0] == REG_PRESENT_POSITION:
                pos = self.pos[sid]
                self._reply(sid, bytes([pos & 0xFF, pos >> 8, 0, 0, 30, 0, 121, 33])[:p[1]])
            elif instr == INST_WRITE:
                self._mem_write(sid, p[0], p[1:])
                self._reply(sid, b"")
        return len(data)

    def _mem_write(self, sid, addr, data):
        if sid not in self.pos:
            return
        for k, b in enumerate(data):
            a = addr + k
            if a == REG_TORQUE_ENABLE:
                self.torque[sid] = b
            elif a == REG_GOAL_POSITION:
                self.goal[sid] = (self.goal[sid] & 0xFF00) | b
            elif a == REG_GOAL_POSITION + 1:
                self.goal[sid] = (self.goal[sid] & 0x00FF) | (b << 8)

    def _reply(self, sid, params):
        self.out += FeetechBus.packet(sid, 0, params)  # status packet: "instr" slot = error byte 0
        self.in_waiting = len(self.out)

    def read(self, n=1):
        d, self.out = self.out[:n], self.out[n:]
        self.in_waiting = len(self.out)
        return d

    def reset_input_buffer(self):
        self.out, self.in_waiting = b"", 0

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Keyboard (Windows: msvcrt, Linux/macOS: termios) - no extra packages
# --------------------------------------------------------------------------- #
class Keyboard:
    def __enter__(self):
        if os.name == "nt":
            import msvcrt
            self._ms = msvcrt
            os.system("")  # enable ANSI escape codes in the Windows console
        else:
            import termios
            import tty
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *a):
        if os.name != "nt":
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def keys(self) -> list[str]:
        out = []
        if os.name == "nt":
            while self._ms.kbhit():
                c = self._ms.getwch()
                if c in ("\x00", "\xe0"):  # arrow/function keys: ignore
                    self._ms.getwch()
                    continue
                out.append(c)
        else:
            import select
            while select.select([sys.stdin], [], [], 0)[0]:
                data = os.read(self._fd, 64).decode(errors="ignore")
                i = 0
                while i < len(data):
                    if data[i] == "\x1b" and i + 1 < len(data) and data[i + 1] in "[O":
                        i += 3  # skip arrow-key escape sequences
                        continue
                    out.append(data[i])
                    i += 1
        return out


# --------------------------------------------------------------------------- #
# Tick bookkeeping: ranges may wrap through 0/4095, so we work in "unwrapped" ticks
# --------------------------------------------------------------------------- #
def wrap_diff(a, b):
    """Shortest signed difference a - b in ticks."""
    return (a - b + TICKS // 2) % TICKS - TICKS // 2


def unwrap_into(raw, lo, hi):
    """Pick raw, raw-4096 or raw+4096: whichever is inside (or closest to) [lo, hi]."""
    def dist(u):
        return 0 if lo <= u <= hi else min(abs(u - lo), abs(u - hi))
    return min((raw - TICKS, raw, raw + TICKS), key=dist)


def step_clamped(cur, delta, lo, hi):
    """Move by delta but never further outside [lo, hi] than we already are."""
    if delta > 0:
        return min(cur + delta, max(cur, hi))
    return max(cur + delta, min(cur, lo))


def min_jerk(s):
    s = max(0.0, min(1.0, s))
    return s ** 3 * (10 - 15 * s + 6 * s * s)


# --------------------------------------------------------------------------- #
# Calibration: torque off, user moves every joint through its full range
# --------------------------------------------------------------------------- #
def calibrate(bus: FeetechBus):
    print("\nCALIBRATION\n"
          "Torque will be switched OFF on all 8 servos - HOLD THE ARM so it doesn't fall.\n"
          "Then slowly move EVERY joint (and the gripper) to both of its mechanical ends.\n"
          "Finish with the arm in a nice resting pose (it becomes HOME) and press Enter.\n")
    input("Press Enter to release torque...")
    bus.set_torque(IDS, False)
    first = {}
    for sid in IDS:
        st = bus.read_state(sid)
        if st is None:
            raise SystemExit(f"Servo {sid} not answering")
        first[sid] = st["pos"]
    unw = dict(first)
    prev = dict(first)
    lo, hi = dict(first), dict(first)
    with Keyboard() as kb:
        while True:
            for sid in IDS:
                st = bus.read_state(sid)
                if st is None:
                    continue
                unw[sid] += wrap_diff(st["pos"], prev[sid])
                prev[sid] = st["pos"]
                lo[sid], hi[sid] = min(lo[sid], unw[sid]), max(hi[sid], unw[sid])
            lines = ["\x1b[H\x1b[J  joint             now    min    max   span(deg)"]
            for sid, name, *_ in JOINTS:
                span = (hi[sid] - lo[sid]) * 360 / TICKS
                lines.append(f"  {name:15s} {unw[sid]:6d} {lo[sid]:6d} {hi[sid]:6d}   {span:6.1f}")
            lines.append("\n  Move every joint end to end. Enter = save,  x = abort")
            print("\n".join(lines), flush=True)
            k = kb.keys()
            if "x" in k:
                print("aborted, nothing saved")
                return
            if "\n" in k or "\r" in k:
                break
            time.sleep(0.05)
    data = {"limits": {str(s): {"min": lo[s], "max": hi[s]} for s in IDS},
            "home": {str(s): unw[s] for s in IDS}}
    small = [n for s, n, *_ in JOINTS if hi[s] - lo[s] < 200]
    LIMITS_FILE.write_text(json.dumps(data, indent=2))
    print(f"\nSaved {LIMITS_FILE}")
    if small:
        print("WARNING: these joints barely moved, redo calibration if that's wrong:", ", ".join(small))
    print("Torque is still OFF. Run without --calibrate to control the arm.")


# --------------------------------------------------------------------------- #
# Motions: functions of time around a base pose (dict sid -> unwrapped tick)
# --------------------------------------------------------------------------- #
def sine_motion(base, amps: dict[int, float], freq, cycles, phases=None):
    dur = cycles / freq
    phases = phases or {}

    def f(t):
        env = min_jerk(min(t, 0.5) / 0.5) * min_jerk(min(dur - t, 0.5) / 0.5)  # ease in/out
        return {s: base[s] + env * a * math.sin(2 * math.pi * freq * t + phases.get(s, 0))
                for s, a in amps.items()}, t >= dur
    return f


def goto_motion(start, goal, dur):
    def f(t):
        s = min_jerk(t / dur)
        return {k: start[k] + s * (goal[k] - start[k]) for k in goal}, t >= dur
    return f


def waypoint_motion(start, waypoints, seg_time=2.0, dwell=0.4, loop=False):
    """Smoothly visit each waypoint (min-jerk, then a short pause). loop=True repeats forever."""
    n = len(waypoints)
    period = seg_time + dwell

    def f(t):
        k = int(t // period)
        if not loop and k >= n:
            return dict(waypoints[-1]), True
        a = start if k == 0 else waypoints[(k - 1) % n]
        b = waypoints[k % n]
        s = min_jerk((t - k * period) / seg_time)
        return {sid: a[sid] + s * (b[sid] - a[sid]) for sid in b}, False
    return f

# --------------------------------------------------------------------------- #
# Main control loop
# --------------------------------------------------------------------------- #
class Controller:
    def __init__(self, bus: FeetechBus, no_limits: bool):
        self.bus = bus
        states = {}
        for sid in IDS:
            st = bus.read_state(sid)
            if st is None:
                raise SystemExit(f"Servo {sid} not answering - check wiring/IDs (use --scan)")
            states[sid] = st
        if LIMITS_FILE.exists():
            data = json.loads(LIMITS_FILE.read_text())
            self.lo = {int(k): v["min"] + MARGIN for k, v in data["limits"].items()}
            self.hi = {int(k): v["max"] - MARGIN for k, v in data["limits"].items()}
            self.home = {int(k): v for k, v in data["home"].items()}
        elif no_limits:
            self.lo = {s: states[s]["pos"] - NO_LIMITS_SPAN for s in IDS}
            self.hi = {s: states[s]["pos"] + NO_LIMITS_SPAN for s in IDS}
            self.home = {s: states[s]["pos"] for s in IDS}
        else:
            raise SystemExit(f"No {LIMITS_FILE.name} yet. Run with --calibrate first "
                             f"(or --no-limits for a cautious +-35 deg test).")
        self.present = {s: unwrap_into(states[s]["pos"], self.lo[s], self.hi[s]) for s in IDS}
        self.state = states
        self.target = {s: float(v) for s, v in self.present.items()}
        self.sent = {}
        self.torque = False
        self.step_i = 2
        self.motion = None
        self.motion_name = ""
        self.motion_t0 = 0.0
        self.waypoints: list[dict] = []
        self.msg = "ready"

    # ---- servo I/O ----
    def enable_torque(self, on: bool):
        if on:
            self.read_all()
            self.target = {s: float(v) for s, v in self.present.items()}  # hold where it is: no jump
            self.bus.set_goals({s: round(v) for s, v in self.target.items()})
            self.bus.write(GRIPPER_ID, REG_TORQUE_LIMIT,
                           bytes([GRIPPER_TORQUE_LIMIT & 0xFF, GRIPPER_TORQUE_LIMIT >> 8]))
            self.bus.set_torque(IDS, True)
        else:
            self.stop_motion()
            self.bus.set_torque(IDS, False)
        self.torque = on
        self.sent = {}

    def read_all(self):
        for sid in IDS:
            st = self.bus.read_state(sid)
            if st is not None:
                self.state[sid] = st
                self.present[sid] = unwrap_into(st["pos"], self.lo[sid], self.hi[sid])

    def send(self):
        if not self.torque:
            return
        goals = {}
        for s, v in self.target.items():
            v = round(v)
            if self.sent.get(s) != v:
                goals[s] = v
        if goals:
            self.bus.set_goals(goals)
            self.sent.update(goals)

    # ---- motions ----
    def clamp_all(self, d):
        return {s: min(max(v, self.lo[s]), self.hi[s]) for s, v in d.items()}

    def start_motion(self, name, fn):
        if not self.torque:
            self.msg = "torque is OFF - press space first"
            return
        self.motion, self.motion_name, self.motion_t0 = fn, name, time.monotonic()
        self.msg = f"running: {name}"

    def stop_motion(self, why=""):
        if self.motion:
            self.msg = f"stopped {self.motion_name}{' (' + why + ')' if why else ''}"
        self.motion = None
        self.motion_name = ""

    def span(self, sid, frac, cap):
        """Amplitude = a fraction of the joint's range, capped."""
        half = (self.hi[sid] - self.lo[sid]) / 2
        return max(0.0, min(frac * half, cap))  # goals are clamped to the limits anyway

    def handle_key(self, k):
        step = STEPS[self.step_i] * (4 if k.isupper() else 1)
        kl = k.lower()
        for sid, name, plus, minus in JOINTS:
            if kl in (plus, minus):
                if not self.torque:
                    self.msg = "torque is OFF - press space first"
                    return
                if self.motion:
                    self.stop_motion("manual jog")
                d = step if kl == plus else -step
                self.target[sid] = step_clamped(self.target[sid], d, self.lo[sid], self.hi[sid])
                if self.target[sid] in (self.lo[sid], self.hi[sid]):
                    self.msg = f"{name} at its limit"
                return
        t = {s: v for s, v in self.target.items()}
        if k == "[":
            self.step_i = max(0, self.step_i - 1)
        elif k == "]":
            self.step_i = min(len(STEPS) - 1, self.step_i + 1)
        elif k == " ":
            self.enable_torque(not self.torque)
            self.msg = "torque ON (holding)" if self.torque else "torque OFF - arm is limp, support it!"
        elif k == "\x1b":
            self.stop_motion()
        elif k == "b":
            self.read_all()
            self.home = dict(self.present)
            self.msg = "HOME saved (this session; calibrate again to make it permanent)"
        elif k == "z":
            self.start_motion("go home", goto_motion(t, self.clamp_all(self.home), 2.5))
        elif k == "m":
            self.read_all()
            src = self.target if self.torque else self.present
            self.waypoints.append({s: float(v) for s, v in self.clamp_all(src).items()})
            self.msg = f"waypoint {len(self.waypoints)} saved"
        elif k == "n":
            self.waypoints = []
            self.msg = "waypoints cleared"
        elif k == "1":
            self.start_motion("wave", sine_motion(t, {1: self.span(1, 0.25, 300), 7: self.span(7, 0.3, 400)},
                                                  0.6, 3, {7: math.pi / 2}))
        elif k == "2":
            self.start_motion("nod", sine_motion(t, {6: self.span(6, 0.3, 300)}, 0.8, 3))
        elif k == "3":
            self.start_motion("look around", sine_motion(t, {1: self.span(1, 0.6, 900),
                                                             6: self.span(6, 0.15, 150)}, 0.15, 1,
                                                         {6: math.pi / 2}))
        elif k == "4":
            g = GRIPPER_ID
            amp = (self.hi[g] - self.lo[g]) / 2
            mid = {**t, g: (self.hi[g] + self.lo[g]) / 2}
            seq = goto_motion(t, mid, 0.6)
            osc = sine_motion(mid, {g: amp}, 0.5, 2)
            self.start_motion("gripper open/close", lambda tt: seq(tt)[0:1] + (False,) if tt < 0.6 else osc(tt - 0.6))
        elif k == "5":
            self.start_motion("wrist twist", sine_motion(t, {5: self.span(5, 0.3, 500), 7: self.span(7, 0.4, 700)},
                                                         0.4, 2, {7: math.pi}))
        elif k == "6":
            amps = {1: self.span(1, 0.2, 250), 2: self.span(2, 0.1, 120), 4: self.span(4, 0.12, 150),
                    6: self.span(6, 0.2, 200), 7: self.span(7, 0.2, 300)}
            self.start_motion("dance", sine_motion(t, amps, 0.5, 4,
                                                   {2: 1.0, 4: 2.0, 6: math.pi, 7: math.pi / 2}))
        elif k in ("7", "8"):
            if not self.waypoints:
                self.msg = "no waypoints - press m to save some (torque off + move by hand works well)"
            else:
                self.start_motion("waypoints loop" if k == "8" else "waypoints",
                                  waypoint_motion(t, self.waypoints, loop=(k == "8")))

    def tick(self):
        if self.motion:
            goals, done = self.motion(time.monotonic() - self.motion_t0)
            for s, v in self.clamp_all(goals).items():
                self.target[s] = v
            if done:
                self.msg = f"done: {self.motion_name}"
                self.motion = None
        if not self.torque:
            self.target = {s: float(v) for s, v in self.present.items()}
        self.send()

    def draw(self):
        g = self.state.get(GRIPPER_ID, {})
        out = ["\x1b[H" + __doc__.split("KEYS")[1].split("\n", 1)[1].rstrip() + "\x1b[K", "",
               f"  torque: {'ON ' if self.torque else 'OFF'}   step: {STEPS[self.step_i]} ticks "
               f"({STEPS[self.step_i] * 360 / TICKS:.1f} deg)   waypoints: {len(self.waypoints)}   "
               f"supply: {g.get('volt', 0):.1f} V\x1b[K",
               f"  {'joint':15s} {'pos':>6s} {'target':>7s} {'min':>6s} {'max':>6s} {'load%':>6s} {'temp':>5s}\x1b[K"]
        for sid, name, *_ in JOINTS:
            st = self.state.get(sid, {})
            warn = "  <-- HIGH LOAD" if abs(st.get("load", 0)) > 80 else ""
            warn += "  <-- HOT" if st.get("temp", 0) > 60 else ""
            out.append(f"  {name:15s} {self.present[sid]:6d} {round(self.target[sid]):7d} {self.lo[sid]:6d} "
                       f"{self.hi[sid]:6d} {st.get('load', 0):6.1f} {st.get('temp', 0):5d}{warn}\x1b[K")
        out.append(f"\n  > {self.msg}\x1b[K\x1b[J")
        print("\n".join(out), end="", flush=True)


def find_port() -> str:
    """Pick the Waveshare adapter (WCH CH343/CH340 USB-serial chip) automatically."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    wch = [p for p in ports if p.vid == 0x1A86 or "CH34" in (p.description or "").upper()]
    usb = [p for p in ports if p.vid is not None]  # skips built-in COM1 etc.
    pick = wch or usb
    if len(pick) == 1:
        print(f"using {pick[0].device} ({pick[0].description})")
        return pick[0].device
    listing = "\n".join(f"  {p.device:12s} {p.description}" for p in ports) or "  (no serial ports found)"
    raise SystemExit("Could not pick the adapter's port automatically. Ports:\n" + listing +
                     "\nRun again with --port COMx. No port at all? Check the data cable, jumper on B, "
                     "and install the CH343 driver.")


def open_port(port: str):
    import serial
    ser = serial.Serial(port, 1_000_000, timeout=0.005)
    time.sleep(0.1)
    ser.reset_input_buffer()
    return ser


def main():
    ap = argparse.ArgumentParser(description="ElRobot keyboard control", epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="adapter serial port, e.g. COM7 (default: auto-detect)")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--scan", action="store_true", help="ping servo IDs 1..20 and exit")
    ap.add_argument("--calibrate", action="store_true", help="record joint ranges + home pose")
    ap.add_argument("--no-limits", action="store_true", help="no calibration: allow +-35 deg from start")
    ap.add_argument("--relax-on-exit", action="store_true", help="switch torque off when quitting")
    ap.add_argument("--sim", action="store_true", help="simulated robot, no hardware")
    args = ap.parse_args()

    if args.list:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(f"{p.device:20s} {p.description}")
        return

    if args.sim:
        ser = SimSerial()
    else:
        ser = open_port(args.port or find_port())
    bus = FeetechBus(ser)

    if args.scan:
        found = [i for i in range(1, 21) if bus.ping(i)]
        print("servos found:", found or "none (check jumper = B, 12 V supply on, servo cables seated)")
        missing = [i for i in IDS if i not in found]
        if missing:
            print("missing expected IDs:", missing)
        return

    missing = [i for i in IDS if not bus.ping(i)]
    if missing:
        raise SystemExit(f"Servos {missing} don't answer. Run --scan. Check: jumper on B, 12 V supply on, "
                         f"daisy-chain cables seated, every servo has a unique ID 1-8.")

    if args.calibrate:
        calibrate(bus)
        return

    ctl = Controller(bus, args.no_limits)
    ctl.enable_torque(True)
    ctl.msg = "torque ON, holding the current pose. Use the keys to move."
    print("\x1b[2J", end="")
    period = 1.0 / CONTROL_HZ
    last_read = last_draw = 0.0
    try:
        with Keyboard() as kb:
            while True:
                t0 = time.monotonic()
                keys = kb.keys()
                if "x" in keys or "X" in keys:
                    break
                for k in keys:
                    ctl.handle_key(k)
                if t0 - last_read > (0.05 if not ctl.torque else 0.2):
                    ctl.read_all()
                    last_read = t0
                ctl.tick()
                if t0 - last_draw > 0.1:
                    ctl.draw()
                    last_draw = t0
                time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        if args.relax_on_exit:
            bus.set_torque(IDS, False)
            print("\n\ntorque OFF.")
        else:
            print("\n\nquit - arm is holding its last pose (power off or --relax-on-exit to release).")
        ser.close()


if __name__ == "__main__":
    main()
