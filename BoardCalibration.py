"""Camera poses from a printed ChArUco board (a chessboard with ArUco markers in its white squares).

Every camera that sees the board finds its corners. The main camera (the world origin) is placed
first. Each time a camera that is not placed yet sees the board at the same moment as a placed
camera, while the board is held still somewhere new, that moment is kept as a view. Once a camera
has enough views, its pose relative to the placed camera is fitted to all of them at once
(OpenCV's stereoCalibrate with the lenses fixed: the camera's pose and the board's pose in every
view are adjusted together until the corners line up in both cameras' images). A placed camera
can then place further cameras, so a camera never needs to see the board together with the main
camera itself.

Fitting both cameras' images at once matters: from one 640 x 480 image a board's tilt is only
known to ~1 degree, and chaining two such single-camera estimates put a camera ~35 mm off at 2 m.
Seen by two cameras at once, the board is pinned down by both, as in stereo (~5 mm in a test).
So does moving the board between views: 15 views of one spot fitted the corners to 0.4 px but put
a camera 40 mm off, because the same small corner errors repeat in every view.

Quality, per camera: the reprojection error of the board corners over all its views (px), and how
much the pose changes when any one view is left out (the leave-one-out, or jackknife, standard
error, mm and degrees: an honest uncertainty that assumes nothing about the errors). A camera is
"ready" when all three are small.

Print the board with tools/make_board.py, measure the printed squares with a ruler and put the
real size in board.json (printers often scale the page).
"""
import json
import math
import os
import threading
import time
from collections import Counter

import cv2
import numpy as np

BOARD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "board.json")
# 5 x 4 squares of 95 mm (475 x 380 mm, A2). 640 x 480 cameras find it every time up to 3 m
# when it faces them, but only ~60 % of the time at 3 m and 35 degrees (simulated); an A3 board
# (65 mm squares) is lost beyond 2 m. Hold it between two cameras, 1.5-2 m from each, facing
# halfway between them. 4x4 markers are coarser than 5x5 ones, so they decode at fewer pixels.
DEFAULT_BOARD = {"squares": [5, 4], "square_mm": 95.0, "marker_mm": 71.0, "dictionary": "DICT_4X4_50"}
MIN_CORNERS = 6          # board corners a camera must see to use the view
SAMPLES = 12             # views per camera before its pose is fitted
MAX_VIEWS = 48           # if it is still not ready after this many, it is placed anyway, as NOT READY
# A view is only taken while the board is still -- judged in the image: the corners moved less
# than STILL_PX since the last round, so no motion blur and no difference between the cameras'
# moments (a single camera's 3D board pose jitters ~13 mm and ~1 degree at 2 m, too much to judge
# by) -- and somewhere new: at least this far from every view taken so far.
STILL_PX = 1.0
NEW_VIEW_MM, NEW_VIEW_DEG = 60.0, 7.0
MAX_RMS_PX = 2.0         # a view whose single-camera board pose fits worse than this is not used
READY_RMS_PX = 1.0       # ready: reprojection error below this...
READY_SPREAD_MM = 10.0   # ...and position known to within this (standard error)...
READY_SPREAD_DEG = 0.5   # ...and orientation to within this
INTERVAL_S = 0.12        # one detection round per camera this often


def load_board(path=BOARD_FILE):
    """(board spec dict, cv2 CharucoBoard in mm, CharucoDetector)."""
    spec = dict(DEFAULT_BOARD)
    if os.path.exists(path):
        spec.update(json.load(open(path, encoding="utf-8")))
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    board = cv2.aruco.CharucoBoard(tuple(spec["squares"]), spec["square_mm"], spec["marker_mm"], dictionary)
    return spec, board, cv2.aruco.CharucoDetector(board)


def board_pose(image, K, distortion, board, detector):
    """The board's pose in this camera, X_camera = R @ X_board + t (mm), as (R, t, reprojection
    RMS in px, detected corners (N, 2), their board coordinates (N, 3)); None if too few
    corners are seen."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    objects, pixels = board.matchImagePoints(corners, ids)
    K = np.asarray(K, float)
    distortion = np.zeros(5) if distortion is None else np.asarray(distortion, float)
    ok, rvec, tvec = cv2.solvePnP(objects, pixels, K, distortion, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(objects, pixels, K, distortion, rvec, tvec)
    projected, _ = cv2.projectPoints(objects, rvec, tvec, K, distortion)
    # Both as (N, 2): (N, 1, 2) minus (N, 2) would broadcast every corner against every other.
    pixels = pixels.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - pixels) ** 2, axis=1))))
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), rms, pixels, objects.reshape(-1, 3)


def angle_deg(R_a, R_b):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_a.T @ R_b) - 1) / 2))))


def _apart(a, b, mm, degrees):
    # Are two poses (R, t) at least `mm` or `degrees` apart?
    return np.linalg.norm(a[1] - b[1]) >= mm or angle_deg(a[0], b[0]) >= degrees


def shared_corners(objects_a, objects_b):
    """How many board corners two cameras both saw."""
    return len({tuple(o) for o in np.round(objects_a, 1)} & {tuple(o) for o in np.round(objects_b, 1)})


def stereo_pose(views):
    """Fit a camera's pose relative to one placed camera to all their views at once. Each view:
    {"anchor_seen": (K, distortion, objects, pixels), "own": (K, distortion, objects, pixels)}.
    Returns (R, t) with X_anchor = R @ X_camera + t, and the reprojection RMS (px)."""
    objects, anchor_px, own_px = [], [], []
    for view in views:
        K_a, d_a, o_a, p_a = view["anchor_seen"]
        K_c, d_c, o_c, p_c = view["own"]
        seen_by_anchor = {tuple(o): p for o, p in zip(np.round(o_a, 1), p_a)}
        seen_by_own = {tuple(o): p for o, p in zip(np.round(o_c, 1), p_c)}
        common = [key for key in seen_by_anchor if key in seen_by_own]   # corners both cameras saw
        if len(common) < MIN_CORNERS:
            continue        # OpenCV needs at least 6 per view; step() does not take such views
        objects.append(np.array(common, np.float32))
        anchor_px.append(np.array([seen_by_anchor[k] for k in common], np.float32).reshape(-1, 1, 2))
        own_px.append(np.array([seen_by_own[k] for k in common], np.float32).reshape(-1, 1, 2))
    rms, *_, R, T, _, _ = cv2.stereoCalibrate(objects, anchor_px, own_px, K_a, d_a, K_c, d_c, (640, 480),
                                              flags=cv2.CALIB_FIX_INTRINSIC)
    # stereoCalibrate gives X_own = R @ X_anchor + T; turned around:
    return R.T, -R.T @ T.ravel(), float(rms)


def jackknife(views, R, t):
    """Standard error of a fitted pose (mm, degrees): how much it moves when each view in turn
    is left out (scaled as the jackknife does)."""
    n = len(views)
    shifts, turns = [], []
    for i in range(n):
        R_i, t_i, _ = stereo_pose(views[:i] + views[i + 1:])
        shifts.append(t_i)
        turns.append(angle_deg(R, R_i))
    shifts = np.array(shifts)
    factor = (n - 1) / n
    mm = math.sqrt(factor * np.sum((shifts - shifts.mean(axis=0)) ** 2))
    return mm, math.sqrt(factor * np.sum(np.square(turns)))


class BoardCalibration:
    """One board calibration of the given cameras, relative to the origin camera.

    step() does one detection round on every camera's newest frame; run() repeats it in a
    background thread until every camera is placed, `timeout` passes or cancel() is called.
    Each camera that gets its pose is handed to `placed(camera, R, t, quality)` right away.
    """

    def __init__(self, cameras, origin_id, placed=None, board_file=BOARD_FILE, samples=SAMPLES, timeout=300.0):
        self.cameras = cameras
        self.origin_id = origin_id
        self.placed = placed
        self.spec, self.board, self.detector = load_board(board_file)
        self.samples_needed = samples
        self.timeout = timeout
        self.poses = {origin_id: (np.eye(3), np.zeros(3))}     # camera id -> world pose (R, t)
        self.views = {}           # camera id -> its views
        self.quality = {origin_id: {"rms_px": 0.0, "spread_mm": 0.0, "spread_deg": 0.0, "ready": True}}
        self.corners = {}         # camera id -> board corners seen in its newest frame (for the UI)
        self.distortions = {}     # camera id -> lens distortion coefficients, or None
        self.status = {origin_id: "board: world origin"}
        self.last_board = None    # (camera, its corners) in the previous round, to see if the board is still
        self.running = False
        self.thread = None
        self.started = time.time()

    # --- the session
    def start(self):
        self.running = True
        self.started = time.time()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def cancel(self):
        self.running = False

    def run(self):
        failed = None
        try:
            while self.running and time.time() - self.started < self.timeout:
                began = time.time()
                try:
                    self.step()
                except (cv2.error, ValueError, np.linalg.LinAlgError) as error:
                    # One bad round (an odd detection, a fit that fails) must not end the
                    # session: say so once and carry on with the next frames.
                    message = f"{type(error).__name__}: {str(error).strip().splitlines()[-1]}"
                    if message != failed:
                        print("board calibration: skipped a round:", message)
                        failed = message
                if self.finished():
                    break
                time.sleep(max(0.0, INTERVAL_S - (time.time() - began)))
        finally:
            self.running = False

    def finished(self):
        return all(camera.get_id() in self.poses for camera in list(self.cameras))

    def step(self):
        # One round: find the board in every camera; every camera that is not placed yet and
        # sees it together with a placed camera, while it is held still somewhere new, gets a view.
        seen = {}
        for camera in list(self.cameras):
            colour, _ = camera.get_RGBD(wait=False)
            if colour is None:
                continue
            K, d = np.asarray(camera.get_intrinsic_matrix(), float), self.distortion(camera)
            found = board_pose(colour, K, d, self.board, self.detector)
            self.corners[camera.get_id()] = None if found is None else found[3]
            if found is not None and found[2] <= MAX_RMS_PX:
                seen[camera.get_id()] = (found, K, np.zeros(5) if d is None else np.asarray(d, float))
        anchors = [cid for cid in seen if cid in self.poses]
        still = False
        if anchors:
            best = min(anchors, key=lambda a: seen[a][0][2])           # the sharpest view
            corners = {tuple(np.round(o, 1)): p for o, p in zip(seen[best][0][4], seen[best][0][3])}
            if self.last_board is not None and self.last_board[0] == best:
                shared = [k for k in corners if k in self.last_board[1]]
                still = len(shared) >= MIN_CORNERS and float(np.mean(
                    [np.linalg.norm(corners[k] - self.last_board[1][k]) for k in shared])) < STILL_PX
            self.last_board = (best, corners)
        else:
            self.last_board = None
        for camera in list(self.cameras):
            cid = camera.get_id()
            if cid in self.poses:
                continue
            # Counted: views with the placed camera most of them used (only those are fitted together).
            used = Counter(view["anchor"] for view in self.views.get(cid, []))
            usual, count = used.most_common(1)[0] if used else (None, 0)
            if cid not in seen or not anchors:
                self.status[cid] = (f"board: {count} of {self.samples_needed} views -- "
                                    "show the board to this camera and a calibrated one at once, and hold it still")
                continue
            if not still:
                self.status[cid] = f"board: {count} of {self.samples_needed} views -- hold the board still"
                continue
            # The fit uses the views taken with one placed camera, so keep to the one most of
            # this camera's views already used while it sees the board; else the sharpest.
            anchor = usual if usual in anchors else min(anchors, key=lambda a: seen[a][0][2])
            (R_ab, t_ab, _, p_a, o_a), K_a, d_a = seen[anchor]
            (_, _, _, p_c, o_c), K_c, d_c = seen[cid]
            if shared_corners(o_a, o_c) < MIN_CORNERS:
                self.status[cid] = (f"board: {count} of {self.samples_needed} views -- turn the board so that "
                                    f"camera {str(anchor)[-4:]} and this camera see more of it")
                continue
            R_wa, t_wa = self.poses[anchor]
            board = (R_wa @ R_ab, R_wa @ t_ab + t_wa)                 # where the board is, roughly
            if any(not _apart(board, view["board"], NEW_VIEW_MM, NEW_VIEW_DEG) for view in self.views.get(cid, [])):
                self.status[cid] = (f"board: {count} of {self.samples_needed} views -- now move it to another "
                                    "spot or angle, and hold it still there")
                continue
            self.views.setdefault(cid, []).append({"anchor": anchor, "board": board,
                                                   "anchor_seen": (K_a, d_a, o_a, p_a), "own": (K_c, d_c, o_c, p_c)})
            count = sum(1 for view in self.views[cid] if view["anchor"] == anchor)
            self.status[cid] = (f"board: {count} of {self.samples_needed} views -- now move it to another spot "
                                "or angle, and hold it still there")
            if count >= self.samples_needed:
                self.settle(camera)

    def settle(self, camera):
        # Fit to the views through the placed camera most of them were taken with.
        cid = camera.get_id()
        anchor, _ = Counter(view["anchor"] for view in self.views[cid]).most_common(1)[0]
        views = [view for view in self.views[cid] if view["anchor"] == anchor]
        if len(views) < self.samples_needed:
            # Views taken with different placed cameras cannot be fitted together.
            self.status[cid] = (f"board: {len(views)} of {self.samples_needed} views with camera "
                                f"{str(anchor)[-4:]} -- show the board to this camera and camera "
                                f"{str(anchor)[-4:]} at once")
            return
        R_ac, t_ac, rms = stereo_pose(views)
        sigma_mm, sigma_deg = jackknife(views, R_ac, t_ac)
        ready = rms <= READY_RMS_PX and sigma_mm <= READY_SPREAD_MM and sigma_deg <= READY_SPREAD_DEG
        if not ready and len(self.views[cid]) < MAX_VIEWS:
            # Not good enough yet (the board too far, or moving): keep collecting views.
            self.status[cid] = (f"board: {len(self.views[cid])} views, not ready yet ({rms:.1f} px, "
                                f"±{sigma_mm:.0f} mm) -- more spots, closer, held still")
            return
        R_wa, t_wa = self.poses[anchor]
        R, t = R_wa @ R_ac, R_wa @ t_ac + t_wa
        self.poses[cid] = (R, t)
        seconds = time.time() - self.started        # from pressing the button: the time to ready
        self.quality[cid] = {"rms_px": rms, "spread_mm": sigma_mm, "spread_deg": sigma_deg, "ready": ready,
                             "views": len(views), "through": anchor, "seconds": seconds}
        self.status[cid] = (f"board: {'ready' if ready else 'NOT READY'}, {rms:.1f} px, "
                            f"±{sigma_mm:.1f} mm, ±{sigma_deg:.2f} deg, in {seconds:.0f} s")
        if self.placed is not None:
            self.placed(camera, R, t, self.quality[cid])

    def distortion(self, camera):
        # The colour lens's distortion, when the camera reports it in OpenCV's model (Brown-
        # Conrady); a D435's colour stream reports "inverse" Brown-Conrady, usually all zeros,
        # which OpenCV does not use, so then none. Asked once per camera: SDK calls hold the GIL.
        if camera.get_id() not in self.distortions:
            coefficients = None
            try:
                intrinsics = camera.get_color_intrinsics()
                if "inverse" not in str(intrinsics.model).lower() and any(intrinsics.coeffs):
                    coefficients = list(intrinsics.coeffs)
            except (AttributeError, RuntimeError):
                pass
            self.distortions[camera.get_id()] = coefficients
        return self.distortions[camera.get_id()]
