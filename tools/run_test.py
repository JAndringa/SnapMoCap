"""Run one test from the testing plan with the real app, and make a captioned video of it.

The app starts as usual; this script presses its buttons (Start, Calibrate, Record, tabs), so
nothing in the tracking is changed. While it runs it says every instruction out loud and shows it
in large text, so the person in front of the cameras knows what to do. It films the app's window
and, afterwards, writes a video with a caption under every step, and prints the results.

Tests that need no calibration board:

  placement         one layout of the placement study: calibrate from the person, then --runs
                    recordings of the 60 s movement script (default 3), named <name>_r1, ...
  person-calibration  --runs times (default 5): recalibrate from the person, time it, and record
                    10 s, to measure time to ready and repeatability (T1.2 without the board)
  add-camera        --runs times (default 5): unplug a calibrated camera and plug it back in
                    while tracking runs, and time how long until it is ready again (T1.4)

With the printed board:

  board-vs-person   --runs times (default 3): a board calibration, then a person calibration, with
                    the cameras left where they are; then how well the board calibrations agree
                    (T1.1), and how far each person calibration is from the board's (T1.2, T1.3)

Usage (close the app first):
    python tools/run_test.py placement --name d2.5m
    python tools/run_test.py placement --name n1 --cameras 1
    python tools/run_test.py person-calibration
    python tools/run_test.py add-camera
Videos go to Videos/SnapMoCap tests; recordings to recordings/ as with the Record button.
"""
import argparse
import ctypes
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter
from ctypes import wintypes

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS = os.path.join(os.path.expanduser("~"), "Videos", "SnapMoCap tests")
FPS = 15
CALIBRATION_TIMEOUT_S = 120
# The movement script of the placement study: (seconds, what to do). 60 s in all.
SCRIPT = [(10, "Stand still in the centre"), (20, "Walk around the area"),
          (10, "Move your arms, and cross them in front of you"), (10, "Turn a full circle, slowly"),
          (5, "Bend or squat"), (5, "Step out of view, and come back")]


class Abort(Exception):
    pass


# ---------------------------------------------------------------- window capture
user32, gdi32, dwmapi = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32"), ctypes.WinDLL("dwmapi")


class BIH(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("a", wintypes.LONG), ("b", wintypes.LONG),
                ("c", wintypes.DWORD), ("d", wintypes.DWORD)]


user32.GetWindowDC.argtypes = [wintypes.HWND]
user32.GetWindowDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
gdi32.GetDeviceCaps.argtypes = [wintypes.HDC, ctypes.c_int]
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                            ctypes.c_void_p, ctypes.POINTER(BIH), wintypes.UINT]
dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]


def grab(hwnd):
    """The window's picture without its shadow, also when other windows cover it."""
    dc = user32.GetDC(None)
    scale = gdi32.GetDeviceCaps(dc, 118) / gdi32.GetDeviceCaps(dc, 8)
    user32.ReleaseDC(None, dc)
    rect, frame = wintypes.RECT(), wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame))
    bounds = [round(v / scale) for v in (frame.left, frame.top, frame.right, frame.bottom)]
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    hdc = user32.GetWindowDC(hwnd)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mem, bmp)
    ok = user32.PrintWindow(hwnd, mem, 2)
    info = BIH(ctypes.sizeof(BIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    buffer = np.empty((h, w, 4), np.uint8)
    gdi32.GetDIBits(mem, bmp, 0, h, buffer.ctypes.data, ctypes.byref(info), 0)
    gdi32.SelectObject(mem, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mem)
    user32.ReleaseDC(hwnd, hdc)
    if not ok:
        return None
    x0, y0 = max(0, bounds[0] - rect.left), max(0, bounds[1] - rect.top)
    return buffer[y0:y0 + bounds[3] - bounds[1], x0:x0 + bounds[2] - bounds[0], :3]


def app_window_open():
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        text = ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, text, 64)
        if text.value == "SnapMoCap" and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return bool(found)


# ---------------------------------------------------------------- spoken instructions
class Speaker:
    """Says lines out loud, one after the other, with Windows' own speech (one PowerShell process)."""

    def __init__(self, enabled=True):
        self.process = None
        if enabled:
            script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                      "while ($true) { $l = [Console]::In.ReadLine(); if ($l -eq $null) { break }; $s.Speak($l) }")
            self.process = subprocess.Popen(["powershell", "-NoProfile", "-Command", script], stdin=subprocess.PIPE,
                                            text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def say(self, text):
        if self.process is not None and self.process.poll() is None:
            self.process.stdin.write(text.replace("\n", " ") + "\n")
            self.process.stdin.flush()

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()


# ---------------------------------------------------------------- the test run
class Run:
    def __init__(self, ui, root, args, speaker):
        self.ui, self.root, self.args, self.speaker = ui, root, args, speaker
        self.t0 = time.perf_counter()
        self.events, self.frames, self.results, self.recordings = [], [], [], []
        self.stop_capture = threading.Event()
        self.frame_dir = tempfile.mkdtemp(prefix="snapmocap_test_")
        self.cue = tkinter.Toplevel(root)
        self.cue.title("SnapMoCap test: instructions")
        self.cue.attributes("-topmost", True)
        width = 660
        self.cue.geometry(f"{width}x300+{max(0, root.winfo_screenwidth() - width - 20)}+20")
        self.cue_text = tkinter.Label(self.cue, font=("Segoe UI", 30, "bold"), wraplength=width - 30, justify="center")
        self.cue_text.pack(expand=True, fill="both")
        self.cue_timer = tkinter.Label(self.cue, font=("Segoe UI", 18))
        self.cue_timer.pack(fill="x")
        self.cue_until = None

    def now(self):
        return time.perf_counter() - self.t0

    # what the person and the video see
    def step(self, caption, say=None, seconds=None, show=None):
        """A new step: its caption goes in the video and the instruction window, and is spoken."""
        end = self.now() + seconds if seconds else None
        self.events.append({"t": self.now(), "caption": caption, "end": end})
        print(f"[{self.now():6.1f}s] {caption}", flush=True)
        self.cue_text.config(text=show or caption)
        self.cue_until = end
        if say:
            self.speaker.say(say)

    def result(self, text):
        self.results.append(text)
        print("   result:", text, flush=True)

    def tick_timer(self):
        left = None if self.cue_until is None else self.cue_until - self.now()
        try:
            self.cue_timer.config(text="" if left is None or left < 0 else f"{left:.0f} s")
            self.root.after(200, self.tick_timer)
        except tkinter.TclError:
            pass                                # the window is closing

    # waiting, without blocking the app
    def wait(self, seconds):
        until = self.now() + seconds
        return lambda: self.now() >= until

    def until(self, test, timeout, what):
        deadline = self.now() + timeout

        def check():
            if test():
                return True
            if self.now() > deadline:
                status = "; ".join(f"{self.short(c)}: {self.ui.pose_tracker.get_calibration_status(c.get_id())}"
                                   for c in self.ui.cameras)
                raise Abort(f"gave up after {timeout:.0f} s waiting for {what} (cameras: {status})")
            return False
        return check

    # the app
    def short(self, camera):
        return str(camera.get_id())[-4:]

    def tab(self, key):
        key = sys.modules["UI"].SKELETON if key == "skeleton" else key
        self.ui.notebook.select(self.ui.tabs[key])

    def camera(self, camera_id):
        return next((c for c in self.ui.cameras if c.get_id() == camera_id), None)

    def calibrated(self):
        return len(self.ui.cameras) >= self.args.cameras and all(c.get_calibrated() for c in self.ui.cameras)

    def record(self, name):
        self.ui.run_name.delete(0, "end")
        self.ui.run_name.insert(0, name)
        self.ui.record_button.invoke()
        self.recordings.append(self.ui.recorder.path)

    def stop_recording(self):
        if self.ui.recorder is not None:
            self.ui.record_button.invoke()

    def capture(self, hwnd):
        next_at = time.perf_counter()
        while not self.stop_capture.is_set():
            at, picture = self.now(), grab(hwnd)
            if picture is not None and picture.size:
                path = os.path.join(self.frame_dir, f"{len(self.frames):06d}.jpg")
                cv2.imwrite(path, picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.frames.append({"t": at, "path": path})
            next_at += 1 / FPS
            time.sleep(max(0.0, next_at - time.perf_counter()))


def startup(run):
    """Wait for the cameras, start tracking, and wait until every camera is calibrated."""
    ui, args = run.ui, run.args
    run.step(f"Waiting for {args.cameras} camera{'s' if args.cameras > 1 else ''}",
             say=f"Starting the {args.test} test. Waiting for {args.cameras} cameras.")
    yield run.until(lambda: len(ui.cameras) >= args.cameras and ui.state.name == "PAUSED", 40,
                    f"{args.cameras} cameras (found {len(ui.cameras)}: check the cables)")
    yield run.wait(3)
    silent = [run.short(c) for c in ui.cameras if c.problem()]
    if silent:
        raise Abort(f"camera {', '.join(silent)} sends no frames: unplug it at the camera, plug it back in firmly, "
                    "and try again")
    run.result("cameras: " + ", ".join(f"{run.short(c)} (USB {getattr(c, 'usb', '?')})" for c in ui.cameras))
    ui.pause_resume_button.invoke()
    started = run.now()
    if args.cameras > 1:
        run.step("Calibrating from the person", say="Walk around slowly, in view of all cameras, until I say ready.",
                 show="Walk around slowly, in view of all cameras")
        # Show a camera that is calibrating; the first one becomes the main camera once tracking runs.
        if len(ui.cameras) > 1:
            run.tab(ui.cameras[1].get_id())
    yield run.until(run.calibrated, CALIBRATION_TIMEOUT_S, "every camera to calibrate")
    if args.cameras > 1:
        run.result(f"calibrated in {run.now() - started:.1f} s: " + ", ".join(
            f"{run.short(c)} {ui.pose_tracker.get_calibration_status(c.get_id())}" for c in ui.cameras))
        run.step("All cameras calibrated", say="Ready.")
        yield run.wait(2)


def placement(run):
    ui, args = run.ui, run.args
    yield from startup(run)
    if args.calibration == "board":
        # Recorded after a board calibration instead of the person-based one from startup.
        yield from board_calibration(run, 1, total=1)
        yield run.wait(3)
    for i in range(1, args.runs + 1):
        run.tab("skeleton")
        # 10 s: after the calibration walk, 6 s was not enough to reach the centre and stand still.
        run.step(f"{args.name}: run {i} of {args.runs} -- get ready", seconds=10,
                 say=f"Run {i} of {args.runs}. Go to the centre and stand still. Recording starts in 10 seconds.",
                 show="Go to the centre and stand still")
        yield run.wait(10)
        run.record(f"{args.name}_r{i}")
        for seconds, what in SCRIPT:
            run.step(f"{args.name} run {i}/{args.runs}, recording: {what}", say=what, seconds=seconds, show=what)
            yield run.wait(seconds)
        run.stop_recording()
        run.step(f"{args.name}: run {i} of {args.runs} recorded", say="Done." if i == args.runs else "Run done.")
        yield run.wait(3)


def person_calibration(run):
    ui, args = run.ui, run.args
    if args.cameras < 2:
        raise Abort("the person-calibration test needs at least 2 cameras")
    yield from startup(run)
    for i in range(1, args.runs + 1):
        ui.calibrate_button.invoke()
        pressed = run.now()
        run.step(f"Calibration {i} of {args.runs}: Calibrate pressed, calibrating from the person",
                 say=f"Calibration {i} of {args.runs}. Walk around slowly, in view of all cameras.",
                 show="Walk around slowly, in view of all cameras")
        yield run.wait(0.5)
        yield run.until(run.calibrated, CALIBRATION_TIMEOUT_S, "every camera to calibrate")
        run.result(f"calibration {i}: ready after {run.now() - pressed:.1f} s: " + ", ".join(
            f"{run.short(c)} {ui.pose_tracker.get_calibration_status(c.get_id())}" for c in ui.cameras))
        run.step(f"Calibration {i} of {args.runs}: ready after {run.now() - pressed:.1f} s; recording 10 s",
                 say="Ready. Keep moving for ten seconds.", seconds=10, show="Keep moving in view")
        run.tab("skeleton")
        run.record(f"t1.2_person_{i}")
        yield run.wait(10)
        run.stop_recording()
        if i < args.runs:
            others = [c for c in ui.cameras if c.get_id() != ui.pose_tracker.origin_id]
            if others:
                run.tab(others[0].get_id())
    run.step("All calibrations done", say="Done.")
    yield run.wait(2)


def add_camera(run):
    ui, args = run.ui, run.args
    if args.cameras < 2:
        raise Abort("the add-camera test needs at least 2 cameras")
    yield from startup(run)
    others = [c.get_id() for c in ui.cameras if c.get_id() != ui.pose_tracker.origin_id]
    target = next((cid for cid in others if args.camera and str(cid).endswith(args.camera)), None)
    if args.camera and target is None:
        raise Abort(f"camera {args.camera} is not one of the calibrated cameras other than the main one")
    target = target or others[0]
    short = str(target)[-4:]
    run.tab("skeleton")
    run.record("t1.4_addcam")
    for i in range(1, args.runs + 1):
        run.step(f"Replug {i} of {args.runs}: unplug camera {short}", say=f"Unplug camera {' '.join(short)} now.",
                 show=f"Unplug camera {short}")
        yield run.until(lambda: run.camera(target) is None or run.camera(target).seconds_without_frames() > 2, 60,
                        f"camera {short} to be unplugged")
        gone, gone_at, poses = run.now(), time.time(), ui.pose_tracker.pose_count
        run.step(f"Replug {i} of {args.runs}: camera {short} unplugged; tracking goes on with the others",
                 say="Wait a moment.", seconds=4, show="Wait...")
        yield run.wait(4)
        rate = (ui.pose_tracker.pose_count - poses) / max(0.1, run.now() - gone)
        run.step(f"Replug {i} of {args.runs}: plug camera {short} back in", say="Now plug it back in.",
                 show=f"Plug camera {short} back in")
        # A frame newer than the unplugging (a restart alone resets the camera's silence timer).
        yield run.until(lambda: run.camera(target) is not None and (run.camera(target).last_frame_at or 0) > gone_at + 4,
                        90, f"camera {short} to send frames again")
        back = run.now()
        camera = run.camera(target)
        run.step(f"Replug {i} of {args.runs}: camera {short} is back (USB {getattr(camera, 'usb', '?')}); "
                 "calibrating it again", say="Walk around in view.", show="Walk around in view")
        # The app resets the camera's calibration a moment after its frames return (it may have
        # been moved); time the recalibration from that reset, not from the old pose.
        reset = {"seen": False, "deadline": run.now() + 15}

        def reset_or_late():
            c = run.camera(target)
            if c is not None and not c.get_calibrated():
                reset["seen"] = True
                return True
            return run.now() > reset["deadline"]
        yield reset_or_late
        yield run.until(lambda: run.camera(target) is not None and run.camera(target).get_calibrated(), 120,
                        f"camera {short} to calibrate again")
        run.result(f"replug {i}: frames back {back - gone:.1f} s after unplugging, ready {run.now() - back:.1f} s "
                   f"after that; {rate:.1f} poses/s while it was out; "
                   + (f"{ui.pose_tracker.get_calibration_status(target)}" if reset["seen"] else
                      "NOT recalibrated: it kept its old pose"))
        run.step(f"Replug {i} of {args.runs}: camera {short} ready again after {run.now() - back:.1f} s", say="Ready.")
        yield run.wait(3)
    run.stop_recording()
    run.step("All replugs done", say="Done.")
    yield run.wait(2)


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1200, 150), daemon=True).start()
    except (ImportError, RuntimeError):
        pass


def save_poses(run, name, seconds=3):
    """A short recording: what matters is the camera poses it stores."""
    run.record(name)
    yield run.wait(seconds)
    run.stop_recording()


def board_calibration(run, i, total=None):
    """One board calibration with the app's Board calibration button, talked through out loud."""
    ui, args = run.ui, run.args
    total = total or args.runs
    others = [c.get_id() for c in ui.cameras if c.get_id() != ui.pose_tracker.origin_id]
    run.step(f"Board calibration {i} of {total}: hold the board where the main camera and another camera see it",
             say=f"Board calibration {i} of {total}. Hold the board where the main camera and another camera both "
                 "see it, about two metres away. Hold it still until you hear a beep, then move it to a new spot.",
             show="Hold the board where two cameras see it. Still until the beep, then a new spot")
    ui.board_button.invoke()
    session, pressed = ui.board_session, run.now()
    progress = {"views": 0, "placed": set(), "said_at": run.now(), "shown": None}

    def check():
        views = sum(len(v) for v in session.views.values())
        if views > progress["views"]:
            beep()
            progress["views"], progress["said_at"] = views, run.now()
        for cid in others:
            if cid in session.poses and cid not in progress["placed"]:
                progress["placed"].add(cid)
                quality = session.quality.get(cid, {})
                run.speaker.say(f"Camera {' '.join(str(cid)[-4:])} {'ready' if quality.get('ready') else 'not ready'}.")
                progress["said_at"] = run.now()
        waiting = [cid for cid in others if cid not in session.poses]
        if waiting and progress["shown"] != waiting[0]:
            progress["shown"] = waiting[0]
            run.tab(waiting[0])
        lines = [f"{str(cid)[-4:]}: {session.status.get(cid, 'waiting').replace('board: ', '')}" for cid in others]
        run.cue_text.config(text="\n".join(lines), font=("Segoe UI", 16, "bold"))
        if waiting and run.now() - progress["said_at"] > 20:
            # No progress for a while: say what the first waiting camera needs.
            hint = session.status.get(waiting[0], "").split("--")[-1].strip()
            run.speaker.say(hint or "Show the board to two cameras at once.")
            progress["said_at"] = run.now()
        return not waiting or not session.running

    yield run.until(check, 330, "the board calibration")
    run.cue_text.config(font=("Segoe UI", 30, "bold"))
    seconds = run.now() - pressed
    if ui.board_session is session and session.running:
        ui.board_button.invoke()                    # stop it: nothing more to place
    parts = []
    for cid in others:
        quality = session.quality.get(cid)
        parts.append(f"{str(cid)[-4:]} " + ("NOT PLACED" if quality is None else
                     f"{'ready' if quality['ready'] else 'NOT READY'}, {quality['rms_px']:.2f} px, "
                     f"+-{quality['spread_mm']:.1f} mm, +-{quality['spread_deg']:.2f} deg, {quality['views']} views"))
    run.result(f"board {i}: {seconds:.0f} s: " + "; ".join(parts))
    run.step(f"Board calibration {i} of {total}: done in {seconds:.0f} s", say="Board calibration done. Put the board away.",
             show="Board calibration done. Put the board away")
    run.tab("skeleton")
    yield from save_poses(run, f"t1.1_board_{i}")


def board_vs_person(run):
    """T1.1-T1.3: board and person calibrations alternated, with the cameras left where they are."""
    ui, args = run.ui, run.args
    if args.cameras < 2:
        raise Abort("comparing calibrations needs at least 2 cameras")
    yield from startup(run)
    for i in range(1, args.runs + 1):
        yield from board_calibration(run, i)
        yield run.wait(4)
        ui.calibrate_button.invoke()
        pressed = run.now()
        run.step(f"Person calibration {i} of {args.runs}: Calibrate pressed",
                 say=f"Person calibration {i} of {args.runs}. Walk around slowly, in view of all cameras.",
                 show="Walk around slowly, in view of all cameras")
        run.tab(ui.cameras[1].get_id())
        yield run.wait(0.5)
        yield run.until(run.calibrated, CALIBRATION_TIMEOUT_S, "every camera to calibrate")
        yield run.wait(3)                           # let the first refinement steps happen, as in normal use
        run.result(f"person {i}: ready after {run.now() - pressed:.1f} s: " + ", ".join(
            f"{run.short(c)} {ui.pose_tracker.get_calibration_status(c.get_id())}" for c in ui.cameras))
        run.step(f"Person calibration {i} of {args.runs}: ready after {run.now() - pressed:.1f} s", say="Ready.")
        run.tab("skeleton")
        yield from save_poses(run, f"t1.2_person_{i}")
        if i < args.runs:
            yield run.wait(3)
    run.step("All calibrations done", say="Done.")
    yield run.wait(2)


TESTS = {"placement": placement, "person-calibration": person_calibration, "add-camera": add_camera,
         "board-vs-person": board_vs_person}


# ---------------------------------------------------------------- the video
def make_video(run, path):
    frames = run.frames
    if len(frames) < 2:
        return None
    first = cv2.imread(frames[0]["path"])
    height, width = first.shape[0] & ~1, first.shape[1] & ~1
    bar_height = 64
    font = ImageFont.truetype("arial.ttf", 19)
    small = ImageFont.truetype("arial.ttf", 15)
    cache = {}

    def bar(text):
        if text not in cache:
            picture = Image.new("RGB", (width, bar_height), (24, 26, 30))
            draw = ImageDraw.Draw(picture)
            use = font if draw.textlength(text, font=font) < width - 24 else small
            draw.text((12, bar_height // 2), text, font=use, fill=(240, 240, 240), anchor="lm")
            cache[text] = np.array(picture)[:, :, ::-1]
        return cache[text]

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height + bar_height))
    index = 0
    for n in range(int((frames[-1]["t"] - frames[0]["t"]) * FPS)):
        t = frames[0]["t"] + n / FPS
        while index + 1 < len(frames) and frames[index + 1]["t"] <= t:
            index += 1
        image = cv2.imread(frames[index]["path"])
        if image is None:
            continue
        image = cv2.resize(image, (width, height)) if image.shape[:2] != (height, width) else image
        current = [e for e in run.events if e["t"] <= t]
        text = current[-1]["caption"] if current else ""
        if current and current[-1]["end"]:
            text += f"  ({max(0, current[-1]['end'] - t):.0f} s left)"
        writer.write(np.vstack([image, bar(text)]))
    writer.release()
    return path


def analyse(run):
    python = sys.executable
    lines = []
    if run.args.test == "placement" and run.recordings:
        # The still part is found, not assumed to be 1-9 s: a person who is late to the centre
        # would otherwise count as jitter.
        out = subprocess.run([python, os.path.join(CODE, "tools", "placement_metrics.py"), *run.recordings,
                              "--ignore", "55:60"], capture_output=True, text=True)
        lines.append(out.stdout + out.stderr)
    if run.args.test == "person-calibration" and len(run.recordings) > 1:
        out = subprocess.run([python, os.path.join(CODE, "tools", "compare_calibrations.py"), *run.recordings],
                             capture_output=True, text=True)
        lines.append(out.stdout + out.stderr)
    if run.args.test == "board-vs-person":
        boards = [p for p in run.recordings if "t1.1_board" in os.path.basename(p)]
        people = [p for p in run.recordings if "t1.2_person" in os.path.basename(p)]
        tool = os.path.join(CODE, "tools", "compare_calibrations.py")
        if len(boards) > 1:
            out = subprocess.run([python, tool, *boards, "--only", "board"], capture_output=True, text=True)
            lines.append("BOARD CALIBRATIONS, against each other (T1.1):\n" + out.stdout + out.stderr)
        if boards and people:
            out = subprocess.run([python, tool, *people, "--reference", boards[0], "--only", "person"],
                                 capture_output=True, text=True)
            lines.append("PERSON CALIBRATIONS, against the first board calibration (T1.2, T1.3):\n" + out.stdout + out.stderr)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("test", choices=TESTS)
    parser.add_argument("--name", default=None, help="layout name, e.g. d2.5m (placement; default: base)")
    parser.add_argument("--cameras", type=int, default=2, help="how many cameras the test uses (default 2)")
    parser.add_argument("--runs", type=int, default=None,
                        help="placement 3, person-calibration 5, add-camera 5, board-vs-person 3")
    parser.add_argument("--camera", help="add-camera: the last digits of the camera to unplug (not the main one)")
    parser.add_argument("--calibration", choices=("person", "board"), default="person",
                        help="placement: record after a person calibration (default) or a board calibration")
    parser.add_argument("--quiet", action="store_true", help="no spoken instructions")
    args = parser.parse_args(argv)
    args.runs = args.runs or (3 if args.test in ("placement", "board-vs-person") else 5)
    args.name = args.name or ("base" if args.test == "placement" else args.test)
    if app_window_open():
        sys.exit("SnapMoCap is already running: close it first (two programs cannot share the cameras)")

    os.chdir(CODE)
    sys.path.insert(0, CODE)
    import UI

    speaker = Speaker(enabled=not args.quiet)
    holder, outcome = {}, {"error": None}
    original_init, original_mainloop = UI.UI.__init__, tkinter.Tk.mainloop

    def capture_init(self):
        holder["ui"] = self
        original_init(self)

    def driven(root, n=0):
        def begin():
            ui = holder.get("ui")
            if ui is None or not root.winfo_ismapped():
                root.after(100, begin)
                return
            run = holder["run"] = Run(ui, root, args, speaker)
            threading.Thread(target=run.capture, args=(int(root.wm_frame(), 16),), daemon=True).start()
            run.tick_timer()
            steps = TESTS[args.test](run)
            state = {"waiting": None}

            def finish(error=None):
                outcome["error"], outcome["finished"] = error, True
                if error:
                    run.step(f"Stopped: {error}", say="The test stopped. " + error)
                run.stop_recording()
                root.after(2500 if error else 500, lambda: (run.stop_capture.set(), ui.stop_button.invoke()))

            def tick():
                try:
                    while True:
                        if state["waiting"] is not None:
                            if not state["waiting"]():
                                root.after(50, tick)
                                return
                            state["waiting"] = None
                        state["waiting"] = next(steps)
                except StopIteration:
                    finish()
                except Abort as error:
                    finish(str(error))
                except Exception as error:       # a bug here must still stop the cameras cleanly
                    finish(f"{type(error).__name__}: {error}")
                    raise
            tick()
        root.after(200, begin)
        return original_mainloop(root, n)

    UI.UI.__init__ = capture_init
    tkinter.Tk.mainloop = driven
    try:
        UI.UI()
    finally:
        UI.UI.__init__, tkinter.Tk.mainloop = original_init, original_mainloop
    run = holder.get("run")
    if run is None:
        speaker.close()
        sys.exit("the app closed before the test started")
    run.stop_capture.set()
    speaker.close()
    if not outcome.get("finished"):
        outcome["error"] = "the app was closed before the test finished"

    os.makedirs(VIDEOS, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(VIDEOS, f"{stamp}_{args.test}_{args.name}" if args.test == "placement" else f"{stamp}_{args.test}")
    video = make_video(run, base + ".mp4")
    analysis = analyse(run)
    summary = [f"test: {args.test}  name: {args.name}  cameras: {args.cameras}  runs: {args.runs}",
               f"outcome: {'stopped: ' + outcome['error'] if outcome['error'] else 'completed'}",
               *[f"  {r}" for r in run.results], "recordings:", *[f"  {p}" for p in run.recordings],
               f"video: {video}", "", analysis]
    with open(base + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(summary))
    with open(base + "_events.json", "w", encoding="utf-8") as fh:
        json.dump(run.events, fh, indent=1)
    shutil.rmtree(run.frame_dir, ignore_errors=True)
    print("\n".join(summary))
    return 1 if outcome["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
