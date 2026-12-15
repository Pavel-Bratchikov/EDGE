#!/usr/bin/python3
"""Use the Arduino stream on Firefly UART7 as a pointer on the X11 desktop."""

import argparse
from collections import deque
from contextlib import contextmanager
import ctypes
import errno
import fcntl
import math
import os
from pathlib import Path
import re
import select
import signal
import sys
import termios
import time


UART = "/dev/ttyS7"
FRAME = re.compile(rb"([0-9]{1,4}),([0-9]{1,4}),([01])\r?")
IDLE_TIMEOUT = 0.18
POLL_INTERVAL = 0.01
CENTER_SAMPLES = 12
CENTER_WINDOW = 110
DEAD_ZONE = 65
MAX_SPEED = 850
DEBOUNCE_SAMPLES = 3


class FrameReader:
    def __init__(self):
        self.pending = b""
        self.discarding = False

    def feed(self, data):
        if self.discarding:
            _, newline, data = data.partition(b"\n")
            if not newline:
                return
            self.discarding = False
        lines = (self.pending + data).split(b"\n")
        self.pending = lines.pop()
        for line in lines:
            match = FRAME.fullmatch(line)
            if match:
                x, y, pressed = map(int, match.groups())
                if x <= 1023 and y <= 1023:
                    yield x, y, bool(pressed)
                    continue
            yield None
        if len(self.pending) > 16:
            self.pending = b""
            self.discarding = True
            yield None


class X11Pointer:
    def __init__(self):
        self.x11 = ctypes.CDLL("libX11.so.6")
        self.xtest = ctypes.CDLL("libXtst.so.6")
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self.x11.XFlush.argtypes = [ctypes.c_void_p]
        self.xtest.XTestQueryExtension.argtypes = [
            ctypes.c_void_p, *([ctypes.POINTER(ctypes.c_int)] * 4)
        ]
        self.xtest.XTestFakeRelativeMotionEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_ulong
        ]
        self.xtest.XTestFakeButtonEvent.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong
        ]

        self.display = self.x11.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("Нужен доступ к графической сессии X11 на Firefly.")
        values = [ctypes.c_int() for _ in range(4)]
        if not self.xtest.XTestQueryExtension(self.display, *map(ctypes.byref, values)):
            self.close()
            raise RuntimeError("В графической сессии недоступно расширение XTEST.")

    def move(self, dx, dy):
        self.xtest.XTestFakeRelativeMotionEvent(self.display, dx, dy, 0)
        self.x11.XFlush(self.display)

    def left(self, pressed):
        self.xtest.XTestFakeButtonEvent(self.display, 1, pressed, 0)
        self.x11.XFlush(self.display)

    def close(self):
        self.x11.XCloseDisplay(self.display)


def axis_speed(value, center):
    offset = value - center
    if abs(offset) <= DEAD_ZONE:
        return 0.0
    span = 1023 - center if offset > 0 else center
    fraction = (abs(offset) - DEAD_ZONE) / (span - DEAD_ZONE)
    return math.copysign(MAX_SPEED * fraction * fraction, offset)


class Joystick:
    def __init__(self, pointer, invert_x=False, invert_y=False):
        self.pointer = pointer
        self.direction = (-1 if invert_x else 1, -1 if invert_y else 1)
        self.samples = deque(maxlen=CENTER_SAMPLES)
        self.left_down = False
        self.reset()

    def reset(self):
        if self.left_down:
            self.pointer.left(False)
            self.left_down = False
        self.samples.clear()
        self.center = None
        self.last_packet = None
        self.speed = (0.0, 0.0)
        self.remainder = (0.0, 0.0)
        self.button_samples = 0

    def receive(self, sample, now):
        if sample is None:
            self.reset()
            return
        if self.last_packet is not None and now - self.last_packet >= IDLE_TIMEOUT:
            self.reset()
        self.last_packet = now

        x, y, pressed = sample
        if self.center is None:
            self.calibrate(x, y, pressed)
            return

        self.speed = (
            self.direction[0] * axis_speed(x, self.center[0]),
            self.direction[1] * axis_speed(y, self.center[1]),
        )
        if pressed == self.left_down:
            self.button_samples = 0
        else:
            self.button_samples += 1
            if self.button_samples >= DEBOUNCE_SAMPLES:
                self.pointer.left(pressed)
                self.left_down = pressed
                self.button_samples = 0

    def calibrate(self, x, y, pressed):
        if pressed or abs(x - 512) > CENTER_WINDOW or abs(y - 512) > CENTER_WINDOW:
            self.samples.clear()
            return
        self.samples.append((x, y))
        if len(self.samples) == CENTER_SAMPLES:
            xs, ys = zip(*self.samples)
            if max(xs) - min(xs) <= 24 and max(ys) - min(ys) <= 24:
                self.center = sum(xs) / CENTER_SAMPLES, sum(ys) / CENTER_SAMPLES
                print("Джойстик готов (UART7).", file=sys.stderr, flush=True)

    def tick(self, now, elapsed):
        if self.last_packet is None:
            return
        if now - self.last_packet >= IDLE_TIMEOUT:
            self.reset()
            return
        if self.center is None:
            return
        sx, sy = self.speed
        remainder_x, remainder_y = self.remainder
        x = remainder_x + sx * elapsed
        y = remainder_y + sy * elapsed
        dx, dy = math.trunc(x), math.trunc(y)
        self.remainder = (x - dx if sx else 0.0, y - dy if sy else 0.0)
        if dx or dy:
            self.pointer.move(dx, dy)


@contextmanager
def serial_port(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    original = None
    try:
        # Coordinate both the standalone process and one started from PLAY_CHESS.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = termios.tcgetattr(fd)
        settings = termios.tcgetattr(fd)
        settings[:6] = [0, 0, termios.CS8 | termios.CLOCAL | termios.CREAD,
                        0, termios.B115200, termios.B115200]
        settings[6][termios.VMIN] = 1
        settings[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSAFLUSH, settings)
        yield fd
    finally:
        if original is not None:
            try:
                termios.tcsetattr(fd, termios.TCSANOW, original)
            except termios.error:
                pass
        os.close(fd)


def follow_serial(fd, joystick, running):
    parser = FrameReader()
    previous = time.monotonic()
    while running():
        readable, _, _ = select.select([fd], [], [], POLL_INTERVAL)
        now = time.monotonic()
        if readable:
            try:
                chunk = os.read(fd, 1024)
            except BlockingIOError:
                continue
            if not chunk:
                raise OSError(errno.ENODEV, "UART7 больше не доступен")
            for frame in parser.feed(chunk):
                joystick.receive(frame, now)
        joystick.tick(now, min(now - previous, 0.04))
        previous = now


def main():
    parser = argparse.ArgumentParser(description="Джойстик Arduino как мышь на Firefly (UART7).")
    parser.add_argument("--invert-x", action="store_true", help="инвертировать горизонталь")
    parser.add_argument("--invert-y", action="store_true", help="инвертировать вертикаль")
    parser.add_argument("--parent", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    stopping = False

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    def running():
        return not stopping and (args.parent is None or os.getppid() == args.parent)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        consoles = Path("/sys/class/tty/console/active").read_text().split()
        if Path(UART).name in consoles:
            raise RuntimeError("UART7 занят системной консолью.")
        pointer = X11Pointer()
    except (OSError, RuntimeError) as error:
        print(f"Джойстик: {error}", file=sys.stderr)
        return 1

    joystick = Joystick(pointer, args.invert_x, args.invert_y)
    last_error = None
    try:
        while running():
            try:
                with serial_port(UART) as fd:
                    last_error = None
                    follow_serial(fd, joystick, running)
            except BlockingIOError:
                # Another instance already owns this serial stream.
                time.sleep(0.5)
            except (OSError, termios.error) as error:
                if str(error) != last_error:
                    last_error = str(error)
                    print(f"Джойстик: {last_error}", file=sys.stderr, flush=True)
                time.sleep(0.5)
            finally:
                joystick.reset()
    finally:
        pointer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
