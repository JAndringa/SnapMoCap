import math
import threading
import time
import traceback
from collections import deque

import numpy as np

from CalibrationEstimate import CalibrationEstimate
from Helper import Helper
from OneEuroFilter import OneEuroFilter

# A joint that was not seen for this long starts a fresh filter, instead of being smoothed
# from where it was before it disappeared.
SMOOTHING_RESET_S = 0.5
# A camera whose newest pose is older than this (frozen, or unplugged) is left out of the fusion.
STALE_POSE_S = 0.5
# Calibration matches are only used while the calibrated cameras' poses are at most this old
# (about one frame at 30 fps), so both sides of a match show the person at nearly the same moment.
MATCH_WINDOW_S = 0.04
# A camera's estimate of a joint this far (mm) from where the other cameras put it is left out
# of the fusion: its depth missed the joint (the wall behind it, another body part) or the
# joint was hidden from that camera. Cameras that agree differ by ~20-100 mm.
OUTLIER_MM = 250.0
# When only two cameras see a joint and they disagree, the one nearer to where the joint was
# in the previous fusion wins, if that is at most this old (seconds).
PREVIOUS_POSE_S = 0.3


class PoseTracker:
    def __init__(self, cameras, poseModel, smoothing=True, min_cutoff=0.5, beta=0.005,
                 joint_offset=50.0, parallel_calibration=True, refine_seconds=10.0,
                 refine_interval=0.5, outlier_mm=OUTLIER_MM, **convergence):
        self.cameras = cameras
        self.poseModel = poseModel
        self.poses2D = {}
        self.depths = {}
        self.pose_time = {}
        self.pose3D = {}
        self.pose3D_raw = {}
        self.pose_count = 0
        self.last_frame = {}
        self.running = False
        self.thread = None
        # Same skin-to-joint-centre correction as the calibrator: the fused joints are what new
        # cameras are calibrated against, so they must be joint centres too.
        self.joint_offset = joint_offset
        # Cameras that are not calibrated yet are calibrated from the tracker's own detections,
        # while tracking runs, so a camera can be plugged in without stopping anything.
        self.parallel_calibration = parallel_calibration
        # A looser stop than CalibrationEstimate's own default (0.2 deg, 5 mm, 0.5 s): the camera
        # is in use sooner, and the refining below makes up the accuracy. In simulation this
        # took the mean time to calibrate from 5.7 to 2.7 s (worst 16 to 6 s), with the same
        # accuracy after refining.
        self.convergence = {"stable_rotation": 0.4, "stable_translation": 10.0, "stable_seconds": 0.3,
                            **convergence}
        self.estimates = {}
        # After a camera has converged, keep refining its pose this long (seconds) from the
        # matches that keep coming in, against the other cameras. 0 turns it off. In simulation
        # (tests/simulate_calibration.py, 6 cameras, 80 calibrations) 10 s of refining cut the
        # error from 0.80 to 0.57 deg and 44 to 35 mm on average, the worst from 2.1 to 1.1 deg.
        self.refine_seconds = refine_seconds
        self.refine_interval = refine_interval
        self.refining = {}         # camera id -> [seconds of refining left, last refit, last update]
        self.world_points = {}     # camera id -> {joint: (world point, confidence)}, this frame
        self.calibration_status = {}
        self.recalibrate_requested = False
        self.reconnected = deque()    # ids of cameras plugged back in, handled by the tracker thread
        # Poses found by a board calibration (BoardCalibration), handed over the same way, and
        # how each camera was calibrated: "board" (with its quality) or "person".
        self.board_results = deque()
        self.board_quality = {}
        # Per-frame log for the placement study (PlacementMetrics.Recorder), when recording.
        self.recorder = None
        self.last_stats = None
        # (time, "ErrorType: message") of the newest error in the tracker thread, for the UI.
        self.last_error = None
        # The camera that defines the world frame (the "main" camera), once there is one.
        self.origin_id = None
        # (time, error) of recent frames, so the UI can average the last second.
        self.errors = deque(maxlen=600)
        # (time, sum of squared distances, number of distances) of the same frames, for the RMSE.
        self.squared = deque(maxlen=600)
        # Outlier rejection in the fusion (None turns it off), and (time, estimates dropped,
        # estimates of joints seen by 2+ cameras) per frame, for the UI.
        self.outlier_mm = outlier_mm
        self.dropped = deque(maxlen=600)
        self.fused_at = None
        self.errors_lock = threading.Lock()
        # One-Euro smoothing of the fused 3D joints. On simulated 30 fps data with 20 mm of
        # noise, these defaults cut the jitter of a still joint from ~32 to ~13 mm while lagging
        # ~17 mm behind a joint moving at 1 m/s. Lower beta is stiller but lags more.
        self.smoothing = smoothing
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.filters = {}
        self.last_seen = {}

    def start(self):
        # Run pose estimation in its own thread so the UI never waits for YOLO.
        if self.running:
            return
        # Start smoothing afresh: after a pause or a recalibration the old state is stale.
        self.filters = {}
        self.last_seen = {}
        self.pose3D = {}
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def loop(self):
        while self.running:
            try:
                if not self.track_pose():
                    time.sleep(0.002)  # no new frames yet
            except Exception as error:
                # One bad frame or a failed YOLO call must not end tracking for good: before,
                # the thread died silently and the UI went on showing the last pose. Report it
                # (the traceback once per kind of error) and carry on.
                message = f"{type(error).__name__}: {error}"
                if self.last_error is None or self.last_error[1] != message:
                    traceback.print_exc()
                self.last_error = (time.time(), message)
                time.sleep(0.05)

    def track_pose(self):
        # Collect the newest unprocessed frame of every camera and run YOLO once on all of them.
        new_cameras = []
        images = []
        depths = []
        for camera in list(self.cameras):
            frame_number = camera.get_frame_number()
            if self.last_frame.get(camera.get_id()) == frame_number:
                continue
            # Keep the depth from the same call: it belongs to exactly this colour frame.
            color, depth = camera.get_RGBD(wait=False)
            if color is None:
                continue
            self.last_frame[camera.get_id()] = frame_number
            new_cameras.append(camera)
            images.append(color)
            depths.append(depth)

        if self.recalibrate_requested:
            self.recalibrate_requested = False
            self.reset_calibration()
        while self.reconnected:
            self.recalibrate_camera(self.reconnected.popleft())
        while self.board_results:
            self.apply_board(*self.board_results.popleft())

        if not images:
            return False

        poses = self.poseModel.estimate_joints_batch(images)
        now = time.time()
        for camera, pose, depth in zip(new_cameras, poses, depths):
            self.poses2D[camera.get_id()] = pose
            self.depths[camera.get_id()] = depth
            self.pose_time[camera.get_id()] = now
        self.pose_count += len(images)
        if self.parallel_calibration:
            self.ensure_origin()
        self.joints_fusion(now)
        if self.parallel_calibration:
            self.calibrate_in_parallel(new_cameras, now)
        recorder = self.recorder
        if recorder is not None:
            recorder.frame(now, {camera.get_id(): pose for camera, pose in zip(new_cameras, poses)},
                           self.pose3D_raw, self.pose3D, self.last_stats)
        return True

    def camera_points(self, camera, pose, depth):
        # The camera's 2D joints as 3D joint centres in its own frame: {name: (xyz, confidence)}.
        # All joints at once: the same as Helper.depth_at, pixel_to_point and joint_centre per
        # joint, but one call per camera instead of one per joint keeps the tracker fast.
        if not pose:
            return {}
        names = list(pose)
        u, v, confidence = np.array([pose[name] for name in names], dtype=float).T
        z = Helper.depths_at(depth, u, v)
        K = camera.get_intrinsic_matrix()
        points = np.stack([(u - K[0][2]) * z / K[0][0], (v - K[1][2]) * z / K[1][1], z], axis=1)
        found = z > 0
        points[found] *= (1 + self.joint_offset / np.linalg.norm(points[found], axis=1))[:, None]
        return {name: (points[k], float(confidence[k])) for k, name in enumerate(names) if found[k]}

    def joints_fusion(self, now=None):
        # Every calibrated camera turns its 2D joints into 3D points in the world frame, which
        # is the frame of the first calibrated camera (x right, y down, z forward, in mm).
        # A joint seen by several cameras becomes one point: the average of their estimates,
        # weighted by YOLO's confidence, leaving out estimates far from the others.
        now = time.time() if now is None else now
        world_points = {}
        for camera in list(self.cameras):
            pose = self.poses2D.get(camera.get_id())
            depth = self.depths.get(camera.get_id())
            R, t = camera.get_rotation_matrix(), camera.get_translation_vector()
            if not pose or depth is None or not camera.get_calibrated() or R is None or t is None:
                continue
            if now - self.pose_time.get(camera.get_id(), now) > STALE_POSE_S:
                continue
            R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
            points = self.camera_points(camera, pose, depth)
            if not points:
                continue
            world = np.array([point for point, _ in points.values()]) @ R.T + t
            world_points[camera.get_id()] = {name: (point, confidence)
                                             for (name, (_, confidence)), point in zip(points.items(), world)}

        self.world_points = world_points
        recent = self.fused_at is not None and now - self.fused_at <= PREVIOUS_POSE_S
        pose3D, errors, squared, (dropped, considered) = self.fuse(
            world_points.values(), self.pose3D_raw if recent else None, self.outlier_mm)
        self.last_stats = {"error": sum(errors) / len(errors) if errors else None, "squared": sum(squared),
                           "distances": len(squared), "dropped": dropped, "considered": considered}
        self.pose3D_raw = pose3D
        self.fused_at = now
        self.pose3D = self.smooth(pose3D) if self.smoothing else pose3D
        stamp = time.time()
        with self.errors_lock:
            if errors:
                self.errors.append((stamp, sum(errors) / len(errors)))
                self.squared.append((stamp, sum(squared), len(squared)))
            if considered:
                self.dropped.append((stamp, dropped, considered))

    @staticmethod
    def fuse(per_camera, previous=None, outlier_mm=OUTLIER_MM):
        # per_camera: {joint: (world point, confidence)} of each camera; previous: the last fused
        # pose, to settle a disagreement between two cameras. Returns the fused pose {joint:
        # (point, number of cameras used)}, the pose error of every joint seen twice or more and
        # the squared distance of each of its estimates to the fused joint (RMSE) -- both over
        # the estimates that were used -- and (estimates dropped, estimates of joints seen twice
        # or more).
        views = {}
        for points in per_camera:
            for name, entry in points.items():
                views.setdefault(name, []).append(entry)
        pose3D, errors, squared, dropped, considered = {}, [], [], 0, 0
        for name, estimates in views.items():
            points = np.array([point for point, _ in estimates])
            weights = np.array([confidence for _, confidence in estimates])
            if len(estimates) > 1:
                considered += len(estimates)
                if outlier_mm is not None:
                    before = (previous or {}).get(name)
                    keep = PoseTracker.inliers(points, weights, None if before is None else before[0], outlier_mm)
                    dropped += len(estimates) - int(keep.sum())
                    points, weights = points[keep], weights[keep]
            fused = (weights[:, None] * points).sum(axis=0) / weights.sum()
            pose3D[name] = (fused, len(points))
            if len(points) > 1:
                # Pose error: there is no ground truth while tracking, so measure how much the
                # cameras disagree -- the mean distance from each camera's estimate to the fused
                # joint. With two cameras that is about half the distance between their estimates.
                distances = np.linalg.norm(points - fused, axis=1)
                errors.append(float(distances.mean()))
                squared.extend((distances ** 2).tolist())
        return pose3D, errors, squared, (dropped, considered)

    @staticmethod
    def inliers(points, weights, previous, outlier_mm):
        # Which of several cameras' estimates of one joint to fuse. With three or more, those
        # within outlier_mm of their median (the median is not pulled by one bad estimate).
        # With two there is no majority: if they are further apart than outlier_mm, keep the
        # one nearer to where the joint just was, or else the more confident one.
        if len(points) == 2:
            if np.linalg.norm(points[0] - points[1]) <= outlier_mm:
                return np.ones(2, bool)
            if previous is not None:
                best = int(np.argmin(np.linalg.norm(points - previous, axis=1)))
            else:
                best = int(np.argmax(weights))
            return np.arange(2) == best
        distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        keep = distances <= outlier_mm
        if not keep.any():
            keep[np.argmin(distances)] = True
        return keep

    def smooth(self, pose3D, now=None):
        # Run every fused joint through its own One-Euro filter. Only the displayed pose is
        # smoothed: the pose error above comes from the raw per-camera estimates, and
        # calibration never sees smoothed data, since smoothing correlates samples over time.
        now = time.time() if now is None else now
        smoothed = {}
        for name, (point, count) in pose3D.items():
            if name not in self.filters or now - self.last_seen.get(name, now) > SMOOTHING_RESET_S:
                self.filters[name] = OneEuroFilter(self.min_cutoff, self.beta)
            self.last_seen[name] = now
            smoothed[name] = (self.filters[name](point, now), count)
        return smoothed

    def ensure_origin(self):
        # With nothing calibrated, the first camera defines the world frame.
        cameras = list(self.cameras)
        if cameras and not any(camera.get_calibrated() for camera in cameras):
            origin = cameras[0]
            origin.set_rotation_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            origin.set_translation_vector([0, 0, 0])
            origin.set_calibration_error(0.0)
            origin.set_calibrated()
            self.origin_id = origin.get_id()
            self.calibration_status[origin.get_id()] = "world origin"
            print("camera:", origin.get_id(), "is the world origin")

    def calibrate_in_parallel(self, new_cameras, now):
        # Calibrate every uncalibrated camera from the detections the tracker already has: its
        # joints are matched by name against the fused 3D joints of the calibrated cameras. No
        # extra YOLO work, tracking never pauses, and the result is directly in the world frame.
        target = self.pose3D_raw
        # Only match against calibrated poses from (nearly) the same moment. Being in the same
        # batch is not the test: with a fast detector a batch often holds a single camera.
        calibrated_times = [self.pose_time[camera.get_id()] for camera in list(self.cameras)
                            if camera.get_calibrated() and camera.get_id() in self.pose_time]
        fresh = bool(calibrated_times) and now - max(calibrated_times) <= MATCH_WINDOW_S
        for camera in new_cameras:
            camera_id = camera.get_id()
            refining = camera_id in self.refining
            if camera.get_calibrated() and not refining:
                continue
            estimate = self.estimates.get(camera_id)
            if estimate is None:
                estimate = self.estimates[camera_id] = CalibrationEstimate(**self.convergence)
            pose, depth = self.poses2D.get(camera_id), self.depths.get(camera_id)
            # Refining matches only against the other cameras, so a camera never fits itself.
            matches = self.calibration_target(camera_id, now) if refining else (target if fresh else {})
            if pose and depth is not None and matches:
                points = self.camera_points(camera, pose, depth)
                shared = [name for name in points if name in matches]
                estimate.add([points[name][0] for name in shared],
                             [matches[name][0] for name in shared],
                             [points[name][1] for name in shared], now)
            if refining:
                self.refine(camera, estimate, now)
            elif estimate.update(now):
                camera.set_rotation_matrix(estimate.R)
                camera.set_translation_vector(estimate.t)
                camera.set_calibration_error(estimate.error)
                camera.set_calibrated()
                print("camera:", camera_id, estimate.status)
                if self.refine_seconds > 0:
                    self.refining[camera_id] = [self.refine_seconds, now, now]
                    estimate.status += ", refining"
                else:
                    del self.estimates[camera_id]
            self.calibration_status[camera_id] = estimate.status

    def calibration_target(self, camera_id, now):
        # The fused pose of the other calibrated cameras whose newest pose is from (nearly) now.
        others = [points for other_id, points in self.world_points.items()
                  if other_id != camera_id and now - self.pose_time.get(other_id, -np.inf) <= MATCH_WINDOW_S]
        return self.fuse(others, outlier_mm=self.outlier_mm)[0]

    def refine(self, camera, estimate, now):
        # A converged camera is already in use; its pose keeps improving from the matches that
        # keep coming in, against the other cameras only, so it never fits itself. While another
        # camera is still calibrating, refits wait: they would move the fused pose that camera is
        # fitting against, and keep it from ever looking stable.
        state = self.refining[camera.get_id()]
        left, last_refit, last_update = state
        state[2] = now
        estimate.status = f"calibrated in {estimate.elapsed(now):.1f} s ({estimate.error:.0f} mm), refining"
        if any(not other.get_calibrated() for other in list(self.cameras)):
            return
        state[0] = left = left - (now - last_update)
        if left <= 0:
            del self.refining[camera.get_id()]
            del self.estimates[camera.get_id()]
            estimate.status = f"calibrated in {estimate.elapsed(now):.1f} s ({estimate.error:.0f} mm)"
            return
        if now - last_refit < self.refine_interval:
            return
        state[1] = now
        fit = estimate.fit()
        if fit is not None and fit[3] >= estimate.min_inliers:
            estimate.R, estimate.t, estimate.error = fit[0], fit[1], fit[2]
            camera.set_rotation_matrix(estimate.R)
            camera.set_translation_vector(estimate.t)
            camera.set_calibration_error(estimate.error)

    def request_recalibration(self):
        # From the UI thread. While tracking runs, the tracker thread does the reset itself at
        # the start of its next cycle, so it never races the fusion.
        if self.running:
            self.recalibrate_requested = True
        else:
            self.reset_calibration()

    def camera_reconnected(self, camera):
        # From another thread: a camera came back after being unplugged, and may have been moved
        # meanwhile, so it calibrates again. While tracking runs, the tracker thread does it.
        if self.running:
            self.reconnected.append(camera.get_id())
        else:
            self.recalibrate_camera(camera.get_id())

    def board_placed(self, camera, R, t, quality, origin_id):
        # From the board calibration's thread: a camera's pose from the board. While tracking
        # runs, the tracker thread applies it, so it never races the parallel calibration.
        if self.running:
            self.board_results.append((camera.get_id(), R, t, quality, origin_id))
        else:
            self.apply_board(camera.get_id(), R, t, quality, origin_id)

    def apply_board(self, camera_id, R, t, quality, origin_id):
        cameras = {camera.get_id(): camera for camera in list(self.cameras)}
        if self.origin_id is None and origin_id in cameras:
            origin = cameras[origin_id]       # the board calibration's world is this camera's frame
            origin.set_rotation_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            origin.set_translation_vector([0, 0, 0])
            origin.set_calibration_error(0.0)
            origin.set_calibrated()
            self.origin_id = origin_id
            self.calibration_status[origin_id] = "world origin"
        camera = cameras.get(camera_id)
        if camera is None or camera_id == self.origin_id:
            return                            # the main camera defines the world: nothing to place
        camera.set_rotation_matrix(np.asarray(R, float))
        camera.set_translation_vector(np.asarray(t, float))
        camera.set_calibration_error(quality["spread_mm"])
        camera.set_calibrated()
        # The board's pose is the better one: no person-based estimate or refining on top of it.
        self.estimates.pop(camera_id, None)
        self.refining.pop(camera_id, None)
        self.board_quality[camera_id] = quality
        self.calibration_status[camera_id] = (
            f"board: {'ready' if quality['ready'] else 'NOT READY'}, {quality['rms_px']:.1f} px, "
            f"\u00b1{quality['spread_mm']:.0f} mm"
            + (f", in {quality['seconds']:.0f} s" if quality.get("seconds") is not None else ""))
        print("camera:", camera_id, self.calibration_status[camera_id])

    def recalibrate_camera(self, camera_id):
        # Place one camera again. The main camera defines the world frame: if that one may have
        # moved, every other camera's pose is suspect too, so all of them calibrate again.
        if camera_id == self.origin_id:
            self.reset_calibration()
            return
        for camera in list(self.cameras):
            if camera.get_id() == camera_id:
                camera.reset_calibration()
        self.estimates.pop(camera_id, None)
        self.refining.pop(camera_id, None)
        self.calibration_status.pop(camera_id, None)
        self.board_quality.pop(camera_id, None)

    def reset_calibration(self):
        # Every camera calibrates again from scratch; the first one becomes the origin again.
        for camera in list(self.cameras):
            camera.reset_calibration()
        self.estimates = {}
        self.refining = {}
        self.world_points = {}
        self.calibration_status = {}
        self.board_quality = {}
        self.origin_id = None
        self.filters = {}
        self.last_seen = {}
        self.pose3D = {}
        self.pose3D_raw = {}

    def get_calibration_status(self, id):
        return self.calibration_status.get(id)

    def get_pose2D(self, id):
        return self.poses2D.get(id)

    def get_pose3D(self):
        # {joint name: (xyz in mm, number of cameras that saw it)}
        return self.pose3D

    def get_average_error(self, seconds=1.0):
        # Average pose error in mm over the last `seconds`, or None when no joint was seen by
        # two or more cameras in that time (with one camera there is nothing to compare).
        since = time.time() - seconds
        with self.errors_lock:
            recent = [error for stamp, error in self.errors if stamp >= since]
        return sum(recent) / len(recent) if recent else None

    def get_dropped_share(self, seconds=1.0):
        # The share of estimates the fusion left out as outliers over the last `seconds`, of
        # all estimates of joints seen by two or more cameras; None when there were none.
        since = time.time() - seconds
        with self.errors_lock:
            recent = [(dropped, considered) for stamp, dropped, considered in self.dropped if stamp >= since]
        considered = sum(c for _, c in recent)
        return sum(d for d, _ in recent) / considered if considered else None

    def get_rmse(self, seconds=1.0):
        # Pose RMSE in mm over the last `seconds`: the root-mean-square distance from every
        # camera's estimate of a joint to the fused joint, over all joints seen by two or more
        # cameras. Like the pose error, a measure of how far the cameras disagree, not of
        # accuracy against ground truth -- but large disagreements weigh more. None when no
        # joint was seen twice in that time.
        since = time.time() - seconds
        with self.errors_lock:
            recent = [(total, count) for stamp, total, count in self.squared if stamp >= since]
        count = sum(count for _, count in recent)
        return math.sqrt(sum(total for total, _ in recent) / count) if count else None
