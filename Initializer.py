import threading
import time

from Camera import Camera, CameraParameters
import pyrealsense2 as rs

# Retries for a camera that could not start: the first after this many seconds, then twice as
# long each time, up to the maximum. Each attempt freezes the app for a moment (see below).
RETRY_FIRST_S = 2.0
RETRY_MAX_S = 30.0
# A known camera that is plugged in but has sent nothing for this long (seconds) is restarted.
# A working one sends a frame at least every 1/6 s, even at its lowest frame rate.
RECONNECT_SILENT_S = 1.0


class Initializer:
    def __init__(self):
        self.ctx = rs.context()
        self.cameras = []
        self.ids = []
        # The SDK says when a camera is plugged in or out, so the device list is only read
        # then. Reading it holds Python's GIL for 0.2-0.6 s: polling it every 2 s froze the
        # whole UI every 2 s. An SDK that cannot tell is polled as before.
        self.devices_changed = threading.Event()
        self.can_notify = hasattr(self.ctx, "set_devices_changed_callback")
        if self.can_notify:
            self.ctx.set_devices_changed_callback(lambda info: self.devices_changed.set())
        self.waiting = False      # a camera was found but could not start yet

    def initialize(self):
        self.detect_cameras()
        return self.cameras

    def watch(self, closing, found, reconnected=None, retry_s=RETRY_FIRST_S, look_now=False):
        """Until `closing` is set, start every camera that is plugged in and hand it to `found`;
        a known camera that was plugged back in is restarted and handed to `reconnected`.
        Looks when the SDK reports a change (and straight away with `look_now`), and while a
        camera could not start, again after retry_s, 2 x retry_s, ... up to RETRY_MAX_S."""
        last_look = 0.0 if look_now else time.time()
        delay = retry_s
        while not closing.wait(0.1):
            due = time.time() - last_look >= delay and (self.waiting or not self.can_notify or look_now)
            if not (self.devices_changed.is_set() or due):
                continue
            notified = self.devices_changed.is_set()
            self.devices_changed.clear()
            look_now = False
            last_look = time.time()
            restarted = []
            try:
                for camera in self.detect_cameras(restarted):
                    found(camera)
                for camera in restarted:
                    if reconnected is not None:
                        reconnected(camera)
            except Exception as error:
                print("camera detection failed:", error)
            # A fresh change starts the retries over; a retry that failed again waits longer.
            delay = retry_s if notified or not self.waiting else min(delay * 2, RETRY_MAX_S)

    @staticmethod
    def usb_type(device):
        try:
            return device.get_info(rs.camera_info.usb_type_descriptor)
        except (AttributeError, RuntimeError):
            return None

    def detect_cameras(self, restarted=None):
        # Start every camera that was not seen before, and return just those. Safe to call
        # repeatedly while the app runs: that is how a camera plugged in later is picked up.
        # A known camera that is plugged in but has gone silent was unplugged and plugged back
        # in (its old stream never recovers): it is restarted and added to `restarted`.
        added = []
        self.waiting = False
        devices = self.ctx.devices
        for device in devices:
            id = device.get_info(rs.camera_info.serial_number)
            if id in self.ids:
                camera = self.cameras[self.ids.index(id)]
                if camera.seconds_without_frames() < RECONNECT_SILENT_S:
                    continue
                camera.usb = self.usb_type(device)
                print("camera:", id, "is back: restarting it")
                try:
                    camera.restart()
                except RuntimeError as error:
                    print("camera:", id, "could not restart yet:", error)
                    self.waiting = True
                    continue
                if restarted is not None:
                    restarted.append(camera)
                continue

            camera = Camera(id, CameraParameters(None, None, None))
            camera.usb = self.usb_type(device)
            try:
                camera.start()
            except RuntimeError as error:
                # A camera that was just plugged in is often not ready yet: try again soon.
                print("camera:", id, "could not start yet:", error)
                self.waiting = True
                continue

            # Depth is aligned to the color stream (see Camera.get_RGBD), so pixels must be
            # deprojected with the color stream's intrinsics, not the depth stream's.
            i = camera.get_color_intrinsics()

            focal_length_y = i.fy
            focal_length_x = i.fx
            principal_point_x = i.ppx
            principal_point_y = i.ppy
            axis_skew = 0  # rs.intrinsics has no skew field; RealSense assumes zero skew

            intrinsicMatrix = [
                [focal_length_x, axis_skew,      principal_point_x],
                [0,              focal_length_y, principal_point_y],
                [0,              0,              1                ]
            ]

            camera.set_intrinsic_matrix(intrinsicMatrix)

            self.cameras.append(camera)
            self.ids.append(id)
            added.append(camera)
        return added
