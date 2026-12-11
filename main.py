import gc
import sys
import threading
import time

from Camera import stop_all
from Initializer import Initializer
from PoseModel import PoseModel
from PoseTracker import PoseTracker
import UI

if __name__ == "__main__":
    headless_mode = False

    for arg in sys.argv:
        if arg == "--help":
            print("Usage: python main.py [--help] [--headless]")
            print("Options:")
            print("  --help      Show this help message and exit")
            print("  --headless  Run without the UI (stop with Ctrl+C)")
            sys.exit(0)
        elif arg == "--headless":
            print("Running in headless mode. UI will not be displayed.")
            headless_mode = True

    if not headless_mode:
        ui = UI.UI()

    else:
        # The same as the UI does, without the window: cameras calibrate in parallel with
        # tracking, and cameras plugged in (or back in) later are picked up.
        poseModel = PoseModel()
        gc.collect()
        gc.freeze()          # see UI.__init__: no ~80 ms garbage-collection pauses
        initializer = Initializer()
        cameras = list(initializer.initialize())
        if not cameras:
            print("No RealSense cameras found.")
            sys.exit(1)
        pose_tracker = PoseTracker(cameras, poseModel)
        closing = threading.Event()

        def found(camera):
            cameras.append(camera)
            print("camera:", camera.get_id(), "plugged in")

        watcher = threading.Thread(target=initializer.watch, args=(closing, found, pose_tracker.camera_reconnected),
                                   daemon=True)
        watcher.start()
        pose_tracker.start()
        print("Tracking: each camera calibrates once it and a calibrated camera both see a person "
              "who moves around. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(5.0)
                error, rmse = pose_tracker.get_average_error(5.0), pose_tracker.get_rmse(5.0)
                dropped = pose_tracker.get_dropped_share(5.0)
                calibrated = sum(1 for camera in cameras if camera.get_calibrated())
                print(f"{calibrated} of {len(cameras)} cameras calibrated, pose error "
                      f"{'n/a' if error is None else f'{error:.0f} mm, RMSE {rmse:.0f} mm'}"
                      f"{'' if dropped is None else f', {dropped:.0%} left out as outliers'}")
                for camera in list(cameras):
                    if camera.problem():
                        print(f"  camera {camera.get_id()}: {camera.problem()}")
                    elif camera.get_calibrated() and camera.get_id() != pose_tracker.origin_id:
                        print(f"  camera {camera.get_id()}: calibration RMSE "
                              f"{camera.get_calibration_error():.0f} mm")
                if pose_tracker.last_error and time.time() - pose_tracker.last_error[0] < 5.0:
                    print(f"  tracking error: {pose_tracker.last_error[1]}")
        except KeyboardInterrupt:
            pass
        finally:
            closing.set()
            pose_tracker.stop()
            watcher.join(timeout=10.0)
            stop_all(cameras)
