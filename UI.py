import gc
import queue
import threading
import tkinter
from tkinter import ttk
from State import State
from PoseModel import PoseModel
from Initializer import Initializer
from PoseTracker import PoseTracker
from PoseView import PoseView
from CombinedView import CombinedView
from BoardCalibration import BoardCalibration
from PlacementMetrics import Recorder
from PIL import Image, ImageTk
from Camera import Camera, CameraParameters, stop_all
import numpy as np
import cv2 as cv
import time

# The UI loop only draws; it is cheap, so it can check for new frames often.
FRAME_INTERVAL_MS = 5
# The 3D skeleton is redrawn at most this often (seconds).
POSE_VIEW_INTERVAL = 0.05
# The combined view rebuilds a point cloud from every camera's depth (~4 ms per camera), so it
# is redrawn less often.
COMBINED_VIEW_INTERVAL = 0.1
# Cameras plugged in while the app runs are found when the SDK reports it; a camera that could
# not start yet is retried this often (seconds).
CAMERA_POLL_S = 2.0
# A camera tab whose camera sends nothing is redrawn this often (seconds), to update its warning.
PROBLEM_REDRAW_S = 0.5
# A tracking error is shown in the side panel for this long (seconds).
ERROR_SHOWN_S = 5.0
# Keys of the two tabs that are not a camera; a camera's tab key is its id.
SKELETON, COMBINED = "skeleton", "combined"
VIEW_BACKGROUND = "#1e2126"

class UI:
    def __init__(self):
        self.state = State.INITIALIZING
        self.cameras = []
        self.cameras_by_id = {}

        # # TEST FOR CAMERAS
        # for i in range(3):
        #     cam = Camera(i, CameraParameters([[0, 0, 0],[0, 0, 0],[0, 0, 1]], None, None))
        #     cam.set_calibrated()
        #     self.cameras.append(cam)

        # Cameras are started on a background thread and handed over to the UI loop; so are
        # cameras plugged in (or back in) later. Starting one holds Python's GIL for ~0.5 s
        # (inside the SDK), which froze the window for 2-3 s when it was done in the window's
        # first tick. Now the cameras at startup start while the model loads, before there is
        # a window to freeze.
        self.initializer = Initializer()
        self.new_cameras = queue.Queue()
        self.reconnected_cameras = queue.Queue()
        self.closing = threading.Event()
        self.watcher = threading.Thread(target=self.watch_for_cameras, daemon=True)
        self.watcher.start()

        self.poseModel = PoseModel()
        # Torch and YOLO leave ~370,000 Python objects behind. Every full garbage collection
        # walked all of them and froze the app for ~80 ms; frozen here, they are skipped (0 ms).
        gc.collect()
        gc.freeze()
        # The tracker also calibrates: every camera that is not calibrated yet is calibrated in
        # parallel with tracking, from the same detections (see PoseTracker.calibrate_in_parallel).
        self.pose_tracker = PoseTracker(self.cameras, self.poseModel)

        self.window = tkinter.Tk()
        self.window.title("SnapMoCap")
        self.window.protocol("WM_DELETE_WINDOW", self.stop_button_pressed)

        self.buttons_frame = tkinter.Frame(self.window)
        self.buttons_frame.pack(side="right")
        self.pause_resume_button = tkinter.Button(self.buttons_frame, text = "Start", command = self.pause_resume_button_pressed)
        self.pause_resume_button.pack()
        self.calibrate_button = tkinter.Button(self.buttons_frame, text = "Calibrate", command = self.calibrate_button_pressed)
        self.calibrate_button.pack()
        # Calibration with the printed board (BoardCalibration); press again to stop.
        self.board_session = None
        self.board_button = tkinter.Button(self.buttons_frame, text="Board calibration",
                                           command=self.board_button_pressed)
        self.board_button.pack()
        self.stop_button = tkinter.Button(self.buttons_frame, text = "Stop", command = self.stop_button_pressed)
        self.stop_button.pack()
        # For the combined view: tint each camera's points, to see which camera shows what and
        # where two calibrations disagree.
        self.colour_by_camera = False
        self.colour_by_camera_var = tkinter.BooleanVar(value=False)
        self.colour_button = tkinter.Checkbutton(self.buttons_frame, text="colour by camera",
                                                 variable=self.colour_by_camera_var,
                                                 command=self.colour_by_camera_toggled)
        self.colour_button.pack()
        # For the 3D skeleton: every joint's name and world position (m) next to it.
        self.coordinates_var = tkinter.BooleanVar(value=False)
        self.coordinates_button = tkinter.Checkbutton(self.buttons_frame, text="joint coordinates",
                                                      variable=self.coordinates_var,
                                                      command=self.coordinates_toggled)
        self.coordinates_button.pack()
        # Recording a run for the placement study (PlacementMetrics): its name, and start / stop.
        self.recorder = None
        tkinter.Label(self.buttons_frame, text="run name:").pack()
        self.run_name = tkinter.Entry(self.buttons_frame, width=16)
        self.run_name.insert(0, "run")
        self.run_name.pack()
        self.record_button = tkinter.Button(self.buttons_frame, text="Record", command=self.record_button_pressed)
        self.record_button.pack()

        self.fps_text = tkinter.Label(self.buttons_frame, justify="left")
        self.fps_text.pack()
        self.frames_shown = 0
        self.pose_count_prev = 0
        self.fps_time = time.time()
        self.last_shown = {}
        self.problem_drawn = {}   # camera id -> when its "no frames" view was last drawn

        # One view at a time, picked with tabs: one per camera, the 3D skeleton, and all cameras'
        # depth combined into one view from the main camera. Only the open tab is drawn;
        # tracking and calibration keep running for every camera, whichever tab is open.
        self.notebook = ttk.Notebook(self.window)
        self.notebook.pack(fill="both", expand=True)
        self.notebook.enable_traversal()     # Ctrl+Tab / Ctrl+Shift+Tab switch tabs
        self.tabs = {}           # tab key -> its frame
        self.tab_keys = {}       # frame's Tk path -> tab key
        self.tab_titles = {}     # tab key -> title on the tab, so it is only changed when needed
        self.labels = {}         # tab key -> the Label that shows its image
        self.photos = {}         # tab key -> (PhotoImage, its size)
        self.view_size = (960, 720)
        self.current = SKELETON  # key of the open tab
        self.drawn = 0.0         # when the open 3D tab was last drawn

        skeleton = self.add_tab(SKELETON, "3D skeleton")
        self.pose_view = PoseView(skeleton)
        self.pose_view.canvas.pack(fill="both", expand=True)
        self.pose_error_text = "pose error: n/a"
        self.add_tab(COMBINED, "Combined 3D")
        self.combined_view = CombinedView()
        # Orbit it like the 3D skeleton; while dragging, redraw on every move, not 10x a second.
        self.combined_view.attach(self.labels[COMBINED])
        for gesture in ("<B1-Motion>", "<MouseWheel>", "<Double-Button-1>"):
            self.labels[COMBINED].bind(gesture, self.redraw_now, add="+")
        self.notebook.bind("<<NotebookTabChanged>>", self.tab_changed)
        self.window.after(100, self.loop)
        self.window.mainloop()

    def loop(self):
        if self.state == State.INITIALIZING:
            # No calibration step: cameras calibrate in parallel once tracking starts.
            self.state = State.PAUSED

        # Cameras found since the last tick get a tab, and calibrate while tracking runs.
        while not self.new_cameras.empty():
            camera = self.new_cameras.get()
            self.add_camera(camera)
            print("camera:", camera.get_id(), "plugged in")
            if len(self.cameras) == 1:
                self.notebook.select(self.tabs[camera.get_id()])
        while not self.reconnected_cameras.empty():
            camera = self.reconnected_cameras.get()
            self.pose_tracker.camera_reconnected(camera)
            self.last_shown.pop(camera.get_id(), None)
            print("camera:", camera.get_id(), "plugged back in: calibrating it again")

        # Only the open tab is drawn; pose estimation runs in its own thread (PoseTracker).
        if self.current == SKELETON:
            if time.time() - self.drawn >= POSE_VIEW_INTERVAL:
                self.drawn = time.time()
                self.draw_pose_view()
        elif self.current == COMBINED:
            if time.time() - self.drawn >= COMBINED_VIEW_INTERVAL:
                self.drawn = time.time()
                self.draw_combined_view()
        elif self.current in self.cameras_by_id:
            self.draw_camera(self.cameras_by_id[self.current])

        self.update_tab_titles()
        self.update_fps()
        self.window.after(FRAME_INTERVAL_MS, self.loop)

    def add_tab(self, key, title, position="end"):
        frame = tkinter.Frame(self.notebook, width=960, height=720, background=VIEW_BACKGROUND)
        # The tab's size comes from the window, never from the image in it, so images scale
        # to the window and not the other way round.
        frame.pack_propagate(False)
        frame.bind("<Configure>", self.view_resized)
        if key != SKELETON:
            label = tkinter.Label(frame, background=VIEW_BACKGROUND, borderwidth=0, highlightthickness=0)
            label.pack(fill="both", expand=True)
            self.labels[key] = label
        self.notebook.insert(position, frame, text=title)
        self.tabs[key] = frame
        self.tab_keys[str(frame)] = key
        self.tab_titles[key] = title
        return frame

    def add_camera(self, camera):
        # Camera tabs come first, in the order the cameras were found, before the 3D tabs.
        self.cameras.append(camera)
        self.cameras_by_id[camera.get_id()] = camera
        self.add_tab(camera.get_id(), self.camera_tab_title(camera),
                     position=self.notebook.index(self.tabs[SKELETON]))

    def camera_tab_title(self, camera):
        name = f"Cam {str(camera.get_id())[-4:]}"
        if camera.problem():
            return f"{name} \u26a0"            # a warning sign: it sends no frames
        if camera.get_id() == self.pose_tracker.origin_id:
            return f"{name} (main)"
        return f"{name} ✓" if camera.get_calibrated() else f"{name} …"

    def update_tab_titles(self):
        # Only one camera is visible at a time, so its tab shows whether it is calibrated.
        for camera in list(self.cameras):
            title = self.camera_tab_title(camera)
            if title != self.tab_titles.get(camera.get_id()):
                self.tab_titles[camera.get_id()] = title
                self.notebook.tab(self.tabs[camera.get_id()], text=title)

    def tab_changed(self, event):
        self.current = self.tab_keys.get(self.notebook.select())
        # Draw the newly opened tab straight away.
        self.last_shown.pop(self.current, None)
        self.drawn = 0.0

    def redraw_now(self, event=None):
        self.drawn = 0.0

    def view_resized(self, event):
        # Every tab has the same size, so whichever one reports it, it holds for all.
        self.view_size = (event.width, event.height)

    def update_fps(self):
        # Once per second: redraws of the open tab, and poses estimated per camera, per second.
        now = time.time()
        elapsed = now - self.fps_time
        if elapsed < 1.0:
            return
        camera_count = max(1, len(self.cameras))
        view_fps = self.frames_shown / elapsed
        pose_fps = (self.pose_tracker.pose_count - self.pose_count_prev) / elapsed / camera_count
        # Over the same second; None while no joint is seen by two or more cameras. Both measure
        # how far the cameras disagree (there is no ground truth while tracking): the mean
        # distance of each camera's estimate to the fused joint, and its root mean square.
        # Estimates far from the other cameras' are left out of the fusion first ("outliers"),
        # so error and RMSE describe the estimates the 3D pose is made of.
        running = self.state == State.RUNNING
        error = self.pose_tracker.get_average_error(elapsed) if running else None
        rmse = self.pose_tracker.get_rmse(elapsed) if running else None
        dropped = self.pose_tracker.get_dropped_share(elapsed) if running else None
        outliers = "n/a" if dropped is None else f"{dropped:.0%}"
        if error is None:
            self.pose_error_text = "pose error: n/a (needs a joint seen by 2+ cameras)"
            short_error = f"error: n/a\nRMSE: n/a\noutliers: {outliers}"
        else:
            self.pose_error_text = (f"pose error: {error:.0f} mm, RMSE {rmse:.0f} mm "
                                    f"(how far the cameras disagree); {outliers} of estimates left out as outliers")
            short_error = f"error: {error:.0f} mm\nRMSE: {rmse:.0f} mm\noutliers: {outliers}"
        # The calibration quality indicator: per camera ready or not, with its error -- for the
        # board the corners' reprojection error, for a person the RMSE of the fit (mm, it keeps
        # updating while the camera refines) -- and READY once every camera is.
        rows, ready = [], 0
        for camera in list(self.cameras):
            name = str(camera.get_id())[-4:]
            board = self.pose_tracker.board_quality.get(camera.get_id())
            if camera.get_id() == self.pose_tracker.origin_id:
                rows.append(f" {name}: ready (main)")
                ready += 1
            elif board is not None:
                rows.append(f" {name}: {'ready' if board['ready'] else 'NOT READY'}, board "
                            f"{board['rms_px']:.1f} px")
                ready += board["ready"]
            elif camera.get_calibrated():
                rows.append(f" {name}: ready, {camera.get_calibration_error():.0f} mm")
                ready += 1
            else:
                rows.append(f" {name}: not ready")
        overall = "READY" if self.cameras and ready == len(self.cameras) else f"NOT READY ({ready} of {len(self.cameras)})"
        text = (f"view: {view_fps:.0f} fps\npose: {pose_fps:.0f} fps\n{short_error}\n"
                f"calibration: {overall}")
        if rows:
            text += "\n" + "\n".join(rows)
        if self.recorder is not None:
            text += f"\nrecording: {now - self.recorder.started:.0f} s"
        if self.board_session is not None and not self.board_session.running:
            self.board_session = None                  # finished (or timed out)
            self.board_button.config(text="Board calibration")
        failure = self.pose_tracker.last_error
        if failure is not None and now - failure[0] < ERROR_SHOWN_S:
            text += f"\ntracking error:\n{failure[1].split(':')[0]}\n(see console)"
        self.fps_text.config(text=text)
        self.frames_shown = 0
        self.pose_count_prev = self.pose_tracker.pose_count
        self.fps_time = now

    def pause_resume_button_pressed(self):
        if self.pause_resume_button['text'] == "Pause":
            self.pause_resume_button.config(text="Resume")
            self.pose_tracker.stop()
            self.state = State.PAUSED
        elif self.pause_resume_button['text'] in ("Resume", "Start"):
            self.pause_resume_button.config(text="Pause")
            self.pose_tracker.start()
            self.state = State.RUNNING

    def calibrate_button_pressed(self):
        # Recalibrate every camera. Tracking keeps running: the first camera becomes the origin
        # again and the others calibrate in parallel. While paused it happens on Start/Resume.
        self.pose_tracker.request_recalibration()

    def board_button_pressed(self):
        # Start a board calibration, or stop the one that is running. The main camera (the
        # world origin) is the one tracking already uses, or else the first camera.
        if self.board_session is not None and self.board_session.running:
            self.board_session.cancel()
            self.board_session = None
            self.board_button.config(text="Board calibration")
            return
        if not self.cameras:
            return
        origin = self.pose_tracker.origin_id or self.cameras[0].get_id()
        self.board_session = BoardCalibration(
            self.cameras, origin,
            placed=lambda camera, R, t, quality: self.pose_tracker.board_placed(camera, R, t, quality, origin))
        if self.pose_tracker.origin_id is None:
            first = self.cameras_by_id[origin]
            self.pose_tracker.board_placed(first, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0],
                                           {"rms_px": 0.0, "spread_mm": 0.0, "spread_deg": 0.0, "ready": True}, origin)
        self.board_session.start()
        self.board_button.config(text="Stop board calibration")

    def record_button_pressed(self):
        # Start or stop writing every frame to recordings/ (see PlacementMetrics).
        if self.recorder is None:
            self.recorder = Recorder(self.run_name.get(), self.cameras, self.pose_tracker)
            self.pose_tracker.recorder = self.recorder
            self.record_button.config(text="Stop recording")
            print("recording to", self.recorder.path)
        else:
            self.pose_tracker.recorder = None
            self.recorder.stop(self.cameras, self.pose_tracker)
            print("recorded", self.recorder.frames, "frames to", self.recorder.path)
            self.recorder = None
            self.record_button.config(text="Record")

    def colour_by_camera_toggled(self):
        self.colour_by_camera = self.colour_by_camera_var.get()

    def coordinates_toggled(self):
        self.pose_view.show_coordinates = self.coordinates_var.get()
        self.redraw_now()

    def stop_button_pressed(self):
        # The window goes at once; the cameras take a few seconds to stop (one 1.4 s, a camera
        # that sends nothing 5.6 s), so they are stopped together, after it is gone. Before,
        # they were stopped one by one with the window frozen, ~7 s with two cameras.
        self.closing.set()
        self.window.withdraw()
        self.window.update_idletasks()
        if self.recorder is not None:
            self.record_button_pressed()               # finish the recording properly
        if self.board_session is not None:
            self.board_session.cancel()
        self.pose_tracker.stop()
        if self.watcher is not None:
            self.watcher.join(timeout=10.0)   # it may be starting a camera right now
        while not self.new_cameras.empty():
            self.cameras.append(self.new_cameras.get())
        stop_all(self.cameras)
        self.window.destroy()

    def watch_for_cameras(self):
        # Pick up cameras plugged in while the app runs. Starting one takes a second or two,
        # so that happens here rather than on the UI thread.
        self.initializer.watch(self.closing, self.new_cameras.put, self.reconnected_cameras.put,
                               retry_s=CAMERA_POLL_S, look_now=True)

    def calibration_text(self, camera):
        session = self.board_session
        if session is not None and session.running and camera.get_id() in session.status:
            return session.status[camera.get_id()]
        status = self.pose_tracker.get_calibration_status(camera.get_id())
        if status is not None:
            return status
        if camera.get_calibrated():
            return "calibrated"
        return "calibrating..." if self.state == State.RUNNING else "press Start to calibrate"

    @staticmethod
    def outlined_text(image, text, position, scale, colour):
        # Text with a black outline, readable on any background. The outline is the same thin
        # text shifted one pixel each way: OpenCV spaces thick text wider, so a thick outline
        # drifts away from the letters along the line.
        x, y = position
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
            cv.putText(image, text, (x + dx, y + dy), cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv.LINE_AA)
        cv.putText(image, text, position, cv.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv.LINE_AA)

    @staticmethod
    def draw_status(image, text, calibrated):
        # The camera's calibration state in its top-left corner: green when calibrated.
        colour = (120, 230, 120) if calibrated else (255, 210, 80)
        UI.outlined_text(image, text, (8, 22), 0.55, colour)

    def draw_camera(self, camera):
        # The open camera tab: its newest frame, with its 2D joints and calibration status.
        problem = camera.problem()
        if problem:
            self.draw_camera_problem(camera, problem)
            return
        frame_number = camera.get_frame_number()
        if self.last_shown.get(camera.get_id()) == frame_number:
            return
        color, _ = camera.get_RGBD(wait=False)
        if color is None:
            return
        self.last_shown[camera.get_id()] = frame_number

        # cvtColor makes a new array, so drawing never touches the shared camera frame.
        image = cv.cvtColor(color, cv.COLOR_BGR2RGB)
        original_width = image.shape[1]
        image = self.fit_to_view(image)
        joints = self.pose_tracker.get_pose2D(camera.get_id()) if self.state == State.RUNNING else None
        if joints:
            # Draw after scaling, so the text has the same readable size at any window size.
            self.draw_joints(image, joints, image.shape[1] / original_width)
        session = self.board_session
        if session is not None and session.running and session.corners.get(camera.get_id()) is not None:
            # The board corners this camera sees, so it is clear when the board is found.
            for x, y in session.corners[camera.get_id()] * (image.shape[1] / original_width):
                cv.circle(image, (int(x), int(y)), 5, (60, 230, 90), 2)
        self.draw_status(image, self.calibration_text(camera), camera.get_calibrated())
        self.show(camera.get_id(), image)
        self.frames_shown += 1

    def draw_camera_problem(self, camera, problem):
        # Instead of an empty or frozen view, say why: its last frame dimmed (if there is one)
        # with the reason over it. Redrawn now and then, so the "for N s" keeps counting.
        if time.time() - self.problem_drawn.get(camera.get_id(), 0.0) < PROBLEM_REDRAW_S:
            return
        self.problem_drawn[camera.get_id()] = time.time()
        self.last_shown.pop(camera.get_id(), None)       # redraw the live view once frames are back
        color, _ = camera.get_RGBD(wait=False)
        image = (cv.cvtColor(color, cv.COLOR_BGR2RGB) // 3 if color is not None
                 else np.full((480, 640, 3), (30, 33, 38), np.uint8))
        image = self.fit_to_view(image)
        self.draw_status(image, self.calibration_text(camera), camera.get_calibrated())
        # The reason, wrapped to the width of the view.
        words, lines = problem.split(), [""]
        for word in words:
            line = f"{lines[-1]} {word}".strip()
            if cv.getTextSize(line, cv.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] > image.shape[1] - 40 and lines[-1]:
                lines.append(word)
            else:
                lines[-1] = line
        top = image.shape[0] // 2 - 15 * len(lines)
        for k, line in enumerate(lines):
            self.outlined_text(image, line, (20, top + 30 * k), 0.6, (255, 170, 90))
        self.show(camera.get_id(), image)
        self.frames_shown += 1

    def show(self, key, image):
        # Paste into the tab's existing photo: ~3x cheaper than making a new one per frame.
        # A new photo is only needed when the size changes.
        picture = Image.fromarray(image)
        photo = self.photos.get(key)
        if photo is None or photo[1] != picture.size:
            photo = self.photos[key] = (ImageTk.PhotoImage(image=picture), picture.size)
            self.labels[key].config(image=photo[0])
        else:
            photo[0].paste(picture)

    @staticmethod
    def draw_joints(image, joints, scale):
        # A dot on every joint with its name and confidence next to it.
        # Labels go on the outer side of the body, so left and right joints don't overlap.
        center_x = sum(x for x, y, confidence in joints.values()) / len(joints) * scale
        placed = []
        for name, (x, y, confidence) in joints.items():
            point = (int(x * scale), int(y * scale))
            cv.circle(image, point, 4, (255, 0, 0), -1)
            text = f"{name} {confidence:.2f}"
            (text_width, _), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            text_x = point[0] - 6 - text_width if point[0] < center_x else point[0] + 6
            text_y = point[1] + 4
            # Move the label down while it overlaps a label that is already drawn.
            while any(abs(text_y - py) < 12 and text_x < px + pw and px < text_x + text_width for px, py, pw in placed):
                text_y += 12
            placed.append((text_x, text_y, text_width))
            UI.outlined_text(image, text, (text_x, text_y), 0.4, (255, 255, 255))

    def fit_to_view(self, img):
        # Scale img (numpy array), keeping its aspect ratio, to fill the tab.
        view_w, view_h = self.view_size
        height, width = img.shape[:2]
        scale = min(view_w / width, view_h / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return cv.resize(img, size, interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)

    def draw_pose_view(self):
        cameras = []
        for camera in list(self.cameras):
            R, t = camera.get_rotation_matrix(), camera.get_translation_vector()
            if camera.get_calibrated() and R is not None and t is not None:
                # A camera sits at t in the world frame and looks along R @ z.
                forward = np.asarray(R, dtype=float) @ np.array([0.0, 0.0, 1.0])
                cameras.append((f"cam {str(camera.get_id())[-4:]}", np.asarray(t, dtype=float), forward))
        pose3D = self.pose_tracker.get_pose3D() if self.state == State.RUNNING else {}
        self.pose_view.draw(pose3D, cameras, self.pose_error_text)
        self.frames_shown += 1

    def draw_combined_view(self):
        # Every calibrated camera's depth as one point cloud, seen through the main camera.
        views, main = [], None
        for camera in list(self.cameras):
            R, t = camera.get_rotation_matrix(), camera.get_translation_vector()
            if not camera.get_calibrated() or R is None or t is None:
                continue
            color, depth = camera.get_RGBD(wait=False)
            if color is None or depth is None:
                continue
            if camera.get_id() == self.pose_tracker.origin_id:
                main = len(views)
            views.append((color, depth, camera.get_intrinsic_matrix(), R, t))
        if main is None:
            image = np.full((480, 640, 3), (38, 33, 30), np.uint8)
            text = "no main camera yet: press Start, the first camera becomes the main camera"
        else:
            # Orbit round the person, or round where the main camera looks when nobody is seen.
            pose3D = self.pose_tracker.get_pose3D() if self.state == State.RUNNING else {}
            target = (np.mean([xyz for xyz, _ in pose3D.values()], axis=0) if pose3D
                      else self.combined_view.default_pivot(views[main][1]))
            view = self.combined_view.view(target)
            image, used = self.combined_view.render(views, main, tint=self.colour_by_camera, view=view)
            seen_from = (f"seen from the main camera (cam {str(self.pose_tracker.origin_id)[-4:]})"
                         if view is None else "orbiting round the person")
            text = f"{used} of {len(self.cameras)} cameras combined, {seen_from}"
        image = self.fit_to_view(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        self.draw_status(image, text, main is not None)
        self.outlined_text(image, "drag: rotate   scroll: zoom   double-click: back to the main camera's view",
                           (8, image.shape[0] - 10), 0.45, (190, 196, 204))
        self.show(COMBINED, image)
        self.frames_shown += 1
