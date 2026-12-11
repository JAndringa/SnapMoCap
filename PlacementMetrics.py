"""Recording and measuring a tracking run, for the camera placement study.

While recording, the tracker writes one line per frame (JSON) to recordings/<time>_<name>.jsonl:
which joints each camera detected (with confidence), the fused 3D joints (raw and smoothed, and
how many cameras each came from), and the fusion's pose error, RMSE and outlier counts. The first
line describes the setup (cameras, their poses and how they were calibrated), the last the end.

analyse() turns a recording into the study's metrics:

  joint detection rate   share of frames each joint is in the 3D skeleton, averaged over the 17
                         joints (also per body part, and per camera for its own 2D detections)
  multi-view rate        share of joint-frames seen by two or more cameras
  static jitter          while the person stands still: RMS distance of each joint from its own
                         mean position (mm), raw and smoothed. The still part is given (--static)
                         or found: the longest stretch where the torso moves < 10 mm (RMS)
  motion jitter          throughout: RMS of each joint's deviation from its centred moving average
                         over +-0.1 s (mm) -- the shake that is not movement. In seconds, not
                         frames: the tracker fuses whenever any camera has a new frame, so the
                         frame rate of a recording grows with the number of cameras
  tracking drop rate     share of frames with fewer than min_joints joints in the 3D skeleton,
                         with the number of drop-outs per minute and their length
  bone-length stability  how much each bone's length varies (standard deviation, mm): bones do
                         not stretch, so this measures error without needing ground truth
  pose error / RMSE      how far the cameras disagree, over the run; outlier share
"""
import json
import math
import os
import threading
import time

import numpy as np

JOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
          "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle"]
GROUPS = {"face": JOINTS[:5], "arms": JOINTS[5:11], "legs": JOINTS[11:]}
BONES = [("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"), ("left_elbow", "left_wrist"),
         ("right_elbow", "right_wrist"), ("left_hip", "left_knee"), ("right_hip", "right_knee"),
         ("left_knee", "left_ankle"), ("right_knee", "right_ankle"), ("left_shoulder", "right_shoulder"),
         ("left_hip", "right_hip")]
TORSO = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
RECORDINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
MOTION_HALF_S = 0.1     # motion jitter: deviation from the average over +-0.1 s (7 frames at 30 fps)


class Recorder:
    """Writes a run to a .jsonl file; frame() is called from the tracker thread."""

    def __init__(self, name, cameras, tracker, folder=RECORDINGS):
        os.makedirs(folder, exist_ok=True)
        # Dots stay, so that run names like t1.2_person_1 or d2.5m are found by the commands in tests/README.md.
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name.strip()).strip(".") or "run"
        self.path = os.path.join(folder, f"{time.strftime('%Y%m%d_%H%M%S')}_{safe}.jsonl")
        self.file = open(self.path, "w", encoding="utf-8")
        self.lock = threading.Lock()
        self.started = time.time()
        self.frames = 0
        self.write({"type": "start", "name": name, "time": self.started,
                    "cameras": self.describe(cameras, tracker),
                    "joint_offset": tracker.joint_offset, "outlier_mm": tracker.outlier_mm})

    @staticmethod
    def describe(cameras, tracker):
        rows = []
        for camera in list(cameras):
            R, t = camera.get_rotation_matrix(), camera.get_translation_vector()
            cid = camera.get_id()
            error = getattr(camera, "get_calibration_error", None)
            rows.append({"id": str(cid), "calibrated": bool(camera.get_calibrated()),
                         "origin": cid == tracker.origin_id,
                         "how": "board" if cid in tracker.board_quality else "person",
                         "status": tracker.get_calibration_status(cid),
                         "board_quality": tracker.board_quality.get(cid),
                         "calibration_error_mm": float(error()) if error and camera.get_calibrated() else None,
                         "R": None if R is None else np.asarray(R, float).tolist(),
                         "t": None if t is None else np.asarray(t, float).tolist(),
                         "usb": getattr(camera, "usb", None)})
        return rows

    def write(self, record):
        with self.lock:
            if self.file is not None:
                self.file.write(json.dumps(record) + "\n")

    def frame(self, now, detected, fused, smoothed, stats):
        self.frames += 1
        self.write({"t": now,
                    "detected": {str(cid): {name: round(float(c), 3) for name, (_, _, c) in pose.items()}
                                 for cid, pose in detected.items()},
                    "fused": {name: [round(float(v), 1) for v in point] + [count]
                              for name, (point, count) in fused.items()},
                    "smoothed": {name: [round(float(v), 1) for v in point] for name, (point, _) in smoothed.items()},
                    "stats": stats})

    def stop(self, cameras, tracker):
        self.write({"type": "stop", "time": time.time(), "frames": self.frames,
                    "cameras": self.describe(cameras, tracker)})
        with self.lock:
            self.file.close()
            self.file = None


def load(path):
    """(start record, frames, stop record or None) of a recording."""
    start, frames, stop = None, [], None
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        kind = record.get("type")
        if kind == "start":
            start = record
        elif kind == "stop":
            stop = record
        else:
            frames.append(record)
    return start, frames, stop


def _window(times, span):
    if span is None:
        return np.zeros(len(times), bool)
    a, b = span
    return (times >= times[0] + a) & (times <= times[0] + b)


def _positions(frames, key):
    """(frames, 17, 3) array of positions, NaN where a joint is missing."""
    out = np.full((len(frames), len(JOINTS), 3), np.nan)
    for i, frame in enumerate(frames):
        for j, name in enumerate(JOINTS):
            if name in frame.get(key, {}):
                out[i, j] = frame[key][name][:3]
    return out


def _static_jitter(points, mask):
    # RMS distance of each joint from its mean over the masked frames, averaged over joints that
    # are there in at least half of them.
    values = []
    for j in range(len(JOINTS)):
        p = points[mask, j]
        p = p[~np.isnan(p[:, 0])]
        if len(p) >= max(3, mask.sum() // 2):
            values.append(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1))))
    return float(np.mean(values)) if values else None


def _motion_jitter(times, points, half_s=MOTION_HALF_S):
    # RMS deviation from a centred moving average over +-half_s seconds, where the joint is in
    # every frame of the window. In seconds rather than frames: the tracker fuses whenever any
    # camera has a new frame, so more cameras give more frames per second.
    residuals = []
    margin = 1e-3
    low = np.searchsorted(times, times - half_s - margin, side="left")
    high = np.searchsorted(times, times + half_s + margin, side="right")
    for i in range(len(times)):
        if times[i] - times[0] < half_s - margin or times[-1] - times[i] < half_s - margin:
            continue
        window = points[low[i]:high[i]]
        whole = ~np.isnan(window[:, :, 0]).any(axis=0)
        if whole.any():
            residuals.extend(np.sum((points[i, whole] - window[:, whole].mean(axis=0)) ** 2, axis=1))
    return float(np.sqrt(np.mean(residuals))) if residuals else None


def find_still(times, raw, seconds=1.5, limit_mm=10.0):
    """The longest stretch (start, end in s from the start) where the torso's centre stays
    within limit_mm (RMS) of its mean over every window of `seconds`; None if there is none."""
    torso = raw[:, [JOINTS.index(n) for n in TORSO]]
    seen = (~np.isnan(torso[:, :, 0])).sum(axis=1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = np.where(seen > 0, np.nansum(torso, axis=1) / seen, np.nan)
    still = np.zeros(len(times), bool)
    start = 0
    for end in range(len(times)):
        while times[end] - times[start] > seconds:
            start += 1
        window = centre[start:end + 1]
        window = window[~np.isnan(window[:, 0])]
        if times[end] - times[start] >= seconds * 0.9 and len(window) >= 3:
            if np.sqrt(np.mean(np.sum((window - window.mean(axis=0)) ** 2, axis=1))) < limit_mm:
                still[start:end + 1] = True
    best, run_start = None, None
    for i, flag in enumerate(list(still) + [False]):
        if flag and run_start is None:
            run_start = i
        elif not flag and run_start is not None:
            if best is None or i - run_start > best[1] - best[0]:
                best = (run_start, i)
            run_start = None
    if best is None:
        return None
    return float(times[best[0]] - times[0]), float(times[best[1] - 1] - times[0])


def analyse(path, static=None, ignore=None, min_joints=8):
    """The metrics of one recording as a dict. static, ignore: (start, end) seconds from the
    start of the recording -- when the person stood still, and a stretch left out of the
    detection and drop rates (e.g. while stepping out of view on purpose)."""
    start, frames, stop = load(path)
    if not frames:
        return {"name": (start or {}).get("name"), "frames": 0}
    times = np.array([f["t"] for f in frames])
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    counted = ~_window(times, ignore)
    raw, smooth = _positions(frames, "fused"), _positions(frames, "smoothed")
    present = ~np.isnan(raw[:, :, 0])
    views = np.zeros(present.shape)
    for i, frame in enumerate(frames):
        for j, name in enumerate(JOINTS):
            if name in frame.get("fused", {}):
                views[i, j] = frame["fused"][name][3]

    result = {"name": start.get("name") if start else os.path.basename(path), "file": os.path.basename(path),
              "frames": len(frames), "seconds": round(duration, 1),
              "fps": round((len(frames) - 1) / duration, 1) if duration else None,
              "cameras": len(start["cameras"]) if start else None}
    rate = present[counted].mean(axis=0) if counted.any() else np.zeros(len(JOINTS))
    result["detection_rate"] = float(rate.mean())
    for group, names in GROUPS.items():
        result[f"detection_{group}"] = float(np.mean([rate[JOINTS.index(n)] for n in names]))
    result["detection_per_joint"] = {name: float(rate[j]) for j, name in enumerate(JOINTS)}
    result["multiview_rate"] = float((views[counted] >= 2).mean()) if counted.any() else 0.0
    per_camera = {}
    for frame in frames:
        for cid, joints in frame.get("detected", {}).items():
            per_camera.setdefault(cid, []).append(len(joints) / len(JOINTS))
    result["camera_detection"] = {cid: float(np.mean(v)) for cid, v in per_camera.items()}

    if static is None:
        static = find_still(times, raw)
    result["static_window_s"] = None if static is None else [round(static[0], 1), round(static[1], 1)]
    mask = _window(times, static) if static is not None else np.zeros(len(times), bool)
    result["static_jitter_mm"] = _static_jitter(raw, mask) if mask.sum() >= 3 else None
    result["static_jitter_smoothed_mm"] = _static_jitter(smooth, mask) if mask.sum() >= 3 else None
    result["motion_jitter_mm"] = _motion_jitter(times, raw)
    result["motion_jitter_smoothed_mm"] = _motion_jitter(times, smooth)

    dropped = (present.sum(axis=1) < min_joints) & counted
    result["drop_rate"] = float(dropped.sum() / counted.sum()) if counted.any() else 0.0
    runs, run = [], None
    for i in range(len(frames)):
        if dropped[i] and run is None:
            run = i
        elif not dropped[i] and run is not None:
            runs.append(times[i] - times[run])
            run = None
    if run is not None:
        runs.append(times[-1] - times[run] + (duration / max(1, len(frames) - 1)))
    minutes = counted.sum() / max(1, len(frames)) * duration / 60.0
    result["dropouts"] = len(runs)
    result["dropouts_per_minute"] = round(len(runs) / minutes, 2) if minutes > 0 else None
    result["dropout_mean_s"] = round(float(np.mean(runs)), 2) if runs else 0.0
    result["dropout_max_s"] = round(float(np.max(runs)), 2) if runs else 0.0

    spreads, lengths = {}, {}
    for a, b in BONES:
        d = np.linalg.norm(raw[:, JOINTS.index(a)] - raw[:, JOINTS.index(b)], axis=1)
        d = d[~np.isnan(d)]
        if len(d) >= 3:
            spreads[f"{a}-{b}"], lengths[f"{a}-{b}"] = float(d.std()), float(d.mean())
    result["bone_std_mm"] = float(np.mean(list(spreads.values()))) if spreads else None
    result["bone_std_per_bone_mm"] = spreads
    result["bone_length_mm"] = lengths

    stats = [f.get("stats") or {} for f in frames]
    errors = [s["error"] for s in stats if s.get("error") is not None]
    distances = sum(s.get("distances", 0) for s in stats)
    considered = sum(s.get("considered", 0) for s in stats)
    result["pose_error_mm"] = float(np.median(errors)) if errors else None
    result["pose_rmse_mm"] = float(math.sqrt(sum(s.get("squared", 0) for s in stats) / distances)) if distances else None
    result["outlier_share"] = sum(s.get("dropped", 0) for s in stats) / considered if considered else None
    def how(camera):
        if camera.get("origin"):
            return "main"
        if camera.get("board_quality"):
            return f"board {camera['board_quality']['rms_px']:.1f} px"
        if not camera.get("calibrated"):
            return "not calibrated"
        error = camera.get("calibration_error_mm")
        return "calibrated" if error is None else f"person {error:.0f} mm"

    result["calibration"] = {c["id"][-4:]: how(c) for c in (stop or start or {}).get("cameras", [])}
    return result
