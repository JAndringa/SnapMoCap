"""The placement study's metrics for one or more recordings (made with the Record button).

Prints one row per run and, with --csv, writes them to a file to compare layouts. The metrics
are defined in PlacementMetrics.py.

Usage:
    python tools/placement_metrics.py recordings                       # every run in the folder
    python tools/placement_metrics.py recordings/20261020_101500_d2.5m.jsonl --static 0:10
    python tools/placement_metrics.py recordings --ignore 55:60 --csv results.csv
    python tools/placement_metrics.py run.jsonl --details              # per joint and per bone too
"""
import argparse
import csv
import glob
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from PlacementMetrics import analyse  # noqa: E402

COLUMNS = [("name", "run", "{}"), ("cameras", "cams", "{}"), ("seconds", "s", "{:.0f}"), ("fps", "fused/s", "{:.0f}"),
           ("detection_rate", "detected", "{:.0%}"), ("detection_face", "face", "{:.0%}"),
           ("detection_arms", "arms", "{:.0%}"), ("detection_legs", "legs", "{:.0%}"),
           ("multiview_rate", "2+ cams", "{:.0%}"), ("static_jitter_mm", "still jitter", "{:.1f}"),
           ("static_jitter_smoothed_mm", "(smoothed)", "{:.1f}"), ("motion_jitter_mm", "motion jitter", "{:.1f}"),
           ("drop_rate", "dropped", "{:.1%}"), ("dropouts_per_minute", "drops/min", "{:.1f}"),
           ("bone_std_mm", "bone sd", "{:.1f}"), ("pose_error_mm", "error", "{:.0f}"),
           ("pose_rmse_mm", "RMSE", "{:.0f}"), ("outlier_share", "outliers", "{:.1%}")]


def span(text):
    if not text:
        return None
    a, b = text.split(":")
    return float(a), float(b)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", help="recordings (.jsonl) or folders of them")
    parser.add_argument("--static", help="start:end seconds the person stood still (default: found)")
    parser.add_argument("--ignore", help="start:end seconds to leave out of detection and drop rates")
    parser.add_argument("--min-joints", type=int, default=8, help="fewer joints than this is a drop (default 8)")
    parser.add_argument("--csv", help="also write the results to this CSV file")
    parser.add_argument("--details", action="store_true", help="per joint, per bone and per camera too")
    args = parser.parse_args()

    files = []
    for path in args.paths:
        files += sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else [path]
    if not files:
        sys.exit("no recordings found")
    results = [analyse(f, span(args.static), span(args.ignore), args.min_joints) for f in files]

    def cell(result, key, fmt):
        value = result.get(key)
        return "-" if value is None else fmt.format(value)

    table = [[title for _, title, _ in COLUMNS]] + [[cell(r, k, f) for k, _, f in COLUMNS] for r in results]
    widths = [max(len(row[i]) for row in table) for i in range(len(COLUMNS))]
    for row in table:
        print("  ".join(value.rjust(width) for value, width in zip(row, widths)))
    print("\nfused/s: skeletons per second -- one whenever any camera has a new frame, so more with more cameras")
    print("jitter, bone sd, error and RMSE in mm; 'still jitter' over", "the given --static span"
          if args.static else "the longest still stretch found in each run")
    for r in results:
        if r.get("frames"):
            print(f"  {r['name']}: still {r['static_window_s']} s, calibration {r['calibration']}")
        if args.details and r.get("frames"):
            print("    detected per joint:", {k: f"{v:.0%}" for k, v in r["detection_per_joint"].items()})
            print("    2D detection per camera:", {k[-4:]: f"{v:.0%}" for k, v in r["camera_detection"].items()})
            print("    bone length sd (mm):", {k: f"{v:.1f}" for k, v in r["bone_std_per_bone_mm"].items()})
    if args.csv:
        keys = [k for k, _, _ in COLUMNS] + ["file", "frames", "dropouts", "dropout_mean_s", "dropout_max_s",
                                             "static_window_s", "calibration"]
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            for r in results:
                writer.writerow({k: r.get(k) for k in keys})
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
