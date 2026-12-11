"""How far apart are the calibrations of the same cameras in different runs?

Every recording (Record button) stores each camera's pose and how it was calibrated. Make a short
recording after each calibration, then compare them: against a reference run (e.g. a board
calibration, to see how far a person-based one is off and whether its "ready" was right), and
with each other (repeatability: how much the pose varies between calibrations of an unmoved
camera). The cameras must not move between the runs, and the same camera must be the main one.

Usage:
    python tools/compare_calibrations.py recordings/*_t1.2_*.jsonl --reference recordings/<board run>.jsonl
    python tools/compare_calibrations.py recordings/*_t1.1_*.jsonl          # repeatability only
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from PlacementMetrics import load  # noqa: E402

GOOD_DEG, GOOD_MM = 2.0, 50.0       # what "ready" should mean (testing plan T1.3)


def angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def poses(path):
    """(name, main camera id, {camera id: (R, t, how it was calibrated)}) at the end of a run."""
    start, _, stop = load(path)
    record = stop or start
    main, cameras = None, {}
    for camera in record["cameras"]:
        if camera["origin"]:
            main = camera["id"]
        if camera["calibrated"] and camera["R"] is not None:
            if camera["origin"]:
                how = "main"
            elif camera.get("board_quality"):
                quality = camera["board_quality"]
                how = (f"board {'ready' if quality.get('ready') else 'NOT READY'}, {quality['rms_px']:.1f} px"
                       if "rms_px" in quality else "board")
                if quality.get("seconds") is not None:
                    how += f", {quality['seconds']:.0f} s"
            else:
                error = camera.get("calibration_error_mm")
                how = "person" + ("" if error is None else f", {error:.0f} mm")
            cameras[camera["id"]] = (np.array(camera["R"]), np.array(camera["t"]), how)
    return start.get("name") or os.path.basename(path), main, cameras


def difference(a, b):
    """Rotation (deg) and position (mm) between two poses of a camera."""
    return angle_deg(a[0].T @ b[0]), float(np.linalg.norm(a[1] - b[1]))


def spread(entries):
    """Repeatability of one camera's pose: RMS angle from the average rotation (deg) and RMS
    distance from the average position (mm)."""
    U, _, Vt = np.linalg.svd(sum(R for R, _, _ in entries))
    mean_R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    mean_t = np.mean([t for _, t, _ in entries], axis=0)
    deg = math.sqrt(np.mean([angle_deg(mean_R.T @ R) ** 2 for R, _, _ in entries]))
    mm = math.sqrt(np.mean([np.sum((t - mean_t) ** 2) for _, t, _ in entries]))
    return deg, mm


def keep(run, how):
    """The run with only the cameras calibrated that way ("board" or "person"), and the main one."""
    name, main, cameras = run
    return name, main, {cid: pose for cid, pose in cameras.items() if cid == main or pose[2].startswith(how)}


def compare(paths, reference=None, only=None):
    """Rows (run, camera, how, deg, mm, good) against the reference, and {camera: (deg, mm, runs)}.
    only: compare only cameras calibrated that way ("board" or "person"). A recording made after
    a board calibration that did not place every camera still holds the others' earlier poses."""
    runs = [poses(p) for p in paths]
    if only:
        runs = [keep(run, only) for run in runs]
    ref = poses(reference) if reference else None
    if ref and any(pose[2].startswith("board") for pose in ref[2].values()):
        ref = keep(ref, "board")                    # the reference is the board's, where it has one
    mains = {main for _, main, _ in runs + ([ref] if ref else [])}
    if len(mains) > 1:
        print(f"warning: the main camera differs between runs ({', '.join(map(str, mains))}); "
              "their poses are in different world frames and cannot be compared")
    rows = []
    if ref:
        for name, main, cameras in runs:
            for cid, pose in sorted(cameras.items()):
                if cid == main or cid not in ref[2]:
                    continue
                deg, mm = difference(ref[2][cid], pose)
                rows.append((name, cid, pose[2], deg, mm, deg < GOOD_DEG and mm < GOOD_MM))
    by_camera = {}
    for name, main, cameras in runs:
        for cid, pose in cameras.items():
            if cid != main:
                by_camera.setdefault(cid, []).append(pose)
    repeat = {cid: spread(entries) + (len(entries),) for cid, entries in by_camera.items() if len(entries) >= 2}
    return rows, repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", help="recordings (.jsonl) or folders of them")
    parser.add_argument("--reference", help="the recording whose calibration is the reference (e.g. the board's)")
    parser.add_argument("--only", choices=("board", "person"), help="compare only cameras calibrated this way")
    args = parser.parse_args()
    files = []
    for path in args.paths:
        files += sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else sorted(glob.glob(path))
    files = [f for f in files if not args.reference or os.path.abspath(f) != os.path.abspath(args.reference)]
    if not files:
        sys.exit("no recordings found")
    rows, repeat = compare(files, args.reference, args.only)
    if args.reference:
        print(f"against {os.path.basename(args.reference)}:")
        print(f"{'run':>24}  {'camera':>6}  {'calibrated as':>24}  {'rotation':>10}  {'position':>8}  "
              f"within {GOOD_DEG:.0f} deg / {GOOD_MM:.0f} mm")
        for name, cid, how, deg, mm, good in rows:
            print(f"{name:>24}  {cid[-4:]:>6}  {how:>24}  {deg:6.2f} deg  {mm:6.0f} mm  {'yes' if good else 'NO'}")
        print()
    print("repeatability (spread of each camera's pose over the runs):")
    for cid, (deg, mm, n) in sorted(repeat.items()):
        print(f"  {cid[-4:]}: +-{deg:.2f} deg and +-{mm:.1f} mm over {n} runs")
    if not repeat:
        print("  needs the same camera in two or more runs")


if __name__ == "__main__":
    main()
