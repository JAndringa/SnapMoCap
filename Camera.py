from dataclasses import dataclass
import threading
import time
import numpy as np
import pyrealsense2 as rs

# A camera that has sent nothing for this long (seconds) is reported as having a problem.
SILENT_S = 2.0


def stop_all(cameras):
    # Stop several cameras at once: stopping one takes 1-5 s, so one after another adds up.
    threads = [threading.Thread(target=camera.stop) for camera in cameras]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


@dataclass
class CameraParameters:
    intrinsicMatrix: list
    rotationMatrix: list
    translationVector: list


class Camera:
    def __init__(self, camera_id, parameters: CameraParameters):
        self.camera_id = camera_id
        self.parameters = parameters
        self.calibrated = False
        self.calibration_error = float('inf')

        self.pipeline = None
        self.profile = None
        self.align = None
        self.usb = None             # the USB link the SDK reports, e.g. "3.2"
        self.started_at = None
        self.last_frame_at = None

        # A background thread reads the camera, so nothing else ever blocks on it.
        self.frame_ready = threading.Condition()
        self.color = None
        self.depth = None
        self.frame_number = 0
        self.running = False
        self.thread = None

    def start(self):
        # A new pipeline every time: after the camera was unplugged, the old one never recovers.
        config = rs.config()
        config.enable_device(str(self.camera_id))
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self.profile = self.pipeline.start(config)
        self.started_at = time.time()
        self.running = True
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.profile is not None:
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass        # the camera was unplugged: there is nothing left to stop
            self.profile = None

    def restart(self):
        # For a camera that was unplugged and plugged back in.
        self.stop()
        self.start()

    def capture_loop(self):
        while self.running:
            try:
                ok, frameset = self.pipeline.try_wait_for_frames(1000)
                if not ok:
                    continue
                frameset = self.align.process(frameset)
                color_frame = frameset.get_color_frame()
                depth_frame = frameset.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                # Copy so the RealSense frame buffer is released right away.
                color = np.asanyarray(color_frame.get_data()).copy()
                depth = np.asanyarray(depth_frame.get_data()).copy()
            except RuntimeError as error:
                # The camera was unplugged, or the SDK hiccupped. Keep going: frames resume, or the
                # camera is restarted once it is plugged back in.
                print("camera:", self.camera_id, "frame error:", error)
                time.sleep(0.5)
                continue
            with self.frame_ready:
                self.color, self.depth = color, depth
                self.frame_number += 1
                self.last_frame_at = time.time()
                self.frame_ready.notify_all()

    def seconds_without_frames(self, now=None):
        # Since the newest frame, or since the camera was (re)started if that is later.
        if self.started_at is None:
            return 0.0
        since = max(self.started_at, self.last_frame_at or 0.0)
        return (time.time() if now is None else now) - since

    def problem(self):
        # Why this camera shows nothing, in a few words, or None while frames are coming in.
        silent = self.seconds_without_frames()
        if silent < SILENT_S:
            return None
        if self.usb and self.usb.startswith("2"):
            # Not a bandwidth limit: a D435 that came up as USB 2.1 here sent nothing even at 6 fps,
            # and another streamed fine on USB 2.1. It falls back to USB 2 when the USB 3 contacts
            # do not connect, the same poor contact that stops the frames.
            return (f"no frames for {silent:.0f} s, and it is connected as USB {self.usb}: the plug is "
                    f"probably not fully in. Unplug it at the camera and plug it back in firmly")
        return f"no frames for {silent:.0f} s: unplugged, or a loose cable?"

    def get_frame_number(self):
        return self.frame_number

    def get_color_intrinsics(self):
        return self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

    def get_intrinsic_matrix(self):
        return self.parameters.intrinsicMatrix

    def get_rotation_matrix(self):
        return self.parameters.rotationMatrix

    def get_translation_vector(self):
        return self.parameters.translationVector

    def get_calibrated(self):
        return self.calibrated

    def get_calibration_error(self):
        return self.calibration_error

    def get_id(self):
        return self.camera_id

    def set_calibration_error(self, error):
        self.calibration_error = error

    def set_intrinsic_matrix(self, intrinsicMatrix):
        self.parameters.intrinsicMatrix = intrinsicMatrix

    def set_rotation_matrix(self, rotationMatrix):
        self.parameters.rotationMatrix = rotationMatrix

    def set_translation_vector(self, translationVector):
        self.parameters.translationVector = translationVector

    def set_calibrated(self):
        self.calibrated = True

    def reset_calibration(self):
        # Forget the pose, so the next calibration places this camera again from scratch.
        self.calibrated = False
        self.calibration_error = float('inf')
        self.parameters.rotationMatrix = None
        self.parameters.translationVector = None

    def get_RGBD(self, wait=True):
        # wait=True blocks until a frame newer than the current one arrives.
        # wait=False returns the latest frame right away ((None, None) before the first one).
        # The returned arrays are shared: do not draw on them in place.
        with self.frame_ready:
            if wait:
                current = self.frame_number
                self.frame_ready.wait_for(lambda: self.frame_number > current or not self.running, timeout=1.0)
            return self.color, self.depth
