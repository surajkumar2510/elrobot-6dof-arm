"""ElRobot bus diagnostic: finds servos at any ID / baud rate, and can set servo IDs.

    python diagnose.py                 # scan everything (takes ~1 minute)
    python diagnose.py --set-id 1 5    # change the servo that is now ID 1 into ID 5
                                       # (connect ONLY that one servo to the adapter!)
Port is auto-detected; add --port COM3 to force it.
"""
import argparse
import time

import serial
from serial.tools import list_ports

BAUDS = [1_000_000, 500_000, 250_000, 128_000, 115_200, 76_800, 57_600, 38_400]
BAUD_CODE = {1_000_000: 0, 500_000: 1, 250_000: 2, 128_000: 3, 115_200: 4, 76_800: 5, 57_600: 6, 38_400: 7}


def packet(sid, instr, params=b""):
    ln = len(params) + 2
    return bytes([0xFF, 0xFF, sid, ln, instr]) + params + bytes([(~(sid + ln + instr + sum(params))) & 0xFF])


def find_port():
    ports = list(list_ports.comports())
    for p in ports:
        print(f"  port {p.device:8s} {p.description}")
    wch = [p.device for p in ports if p.vid == 0x1A86]
    if not wch:
        raise SystemExit("No CH34x adapter port found. Check USB data cable.")
    return wch[0]


def ping(ser, sid):
    ser.reset_input_buffer()
    ser.write(packet(sid, 0x01))
    time.sleep(0.012)
    raw = ser.read(64)
    i = raw.find(b"\xff\xff")
    ok = i >= 0 and len(raw) >= i + 6 and raw[i + 2] == sid and \
        ((~sum(raw[i + 2:i + 5])) & 0xFF) == raw[i + 5]
    return ok, raw


def scan(port):
    found_any = False
    for baud in BAUDS:
        ser = serial.Serial(port, baud, timeout=0.01)
        time.sleep(0.05)
        good, garbage = [], []
        for sid in range(0, 254):
            ok, raw = ping(ser, sid)
            if ok:
                good.append(sid)
            elif raw:
                garbage.append(sid)
        ser.close()
        if good or garbage:
            found_any = True
            print(f"\nbaud {baud}:")
            if good:
                print(f"  servos answering cleanly: {good}")
            if garbage:
                print(f"  IDs that got CORRUPTED replies: {garbage}")
                print("  -> several servos share these IDs (replies collide). Give each servo its own ID:")
                print("     connect ONE servo at a time and run: python diagnose.py --set-id <old> <new>")
        else:
            print(f"baud {baud}: nothing")
    if not found_any:
        print("\nNo reply at any ID or baud rate. Check:\n"
              "  - 12 V supply plugged into the adapter and switched on (servo LEDs flash at power-up)\n"
              "  - jumper cap on B\n"
              "  - cable from adapter to the first servo fully seated (try one servo directly on the adapter)")
    elif found_any:
        print("\nThe control script needs IDs 1..8 at baud 1000000.")


def set_id(port, old, new):
    ser = serial.Serial(port, 1_000_000, timeout=0.02)
    time.sleep(0.05)
    ok, _ = ping(ser, old)
    if not ok:
        raise SystemExit(f"No clean reply from ID {old} at 1 Mbps. Is only ONE servo connected?")
    for addr, val in ((0x37, 0), (0x05, new)):           # unlock EEPROM, write new ID
        ser.write(packet(old, 0x03, bytes([addr, val])))
        time.sleep(0.05)
    ser.write(packet(new, 0x03, bytes([0x37, 1])))        # lock EEPROM again (under the new ID)
    time.sleep(0.05)
    ok, _ = ping(ser, new)
    print(f"ID {old} -> {new}: {'OK' if ok else 'FAILED (try again)'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--set-id", nargs=2, type=int, metavar=("OLD", "NEW"))
    a = ap.parse_args()
    port = a.port or find_port()
    print("using", port)
    if a.set_id:
        set_id(port, *a.set_id)
    else:
        scan(port)
