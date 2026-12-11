import math
import tkinter
import tkinter.font

import numpy as np

# COCO-17 bones as (joint, joint, side); the side picks the colour.
BONES = [
    ("left_ankle", "left_knee", "left"), ("left_knee", "left_hip", "left"),
    ("right_ankle", "right_knee", "right"), ("right_knee", "right_hip", "right"),
    ("left_hip", "right_hip", "centre"),
    ("left_shoulder", "left_hip", "left"), ("right_shoulder", "right_hip", "right"),
    ("left_shoulder", "right_shoulder", "centre"),
    ("left_shoulder", "left_elbow", "left"), ("left_elbow", "left_wrist", "left"),
    ("right_shoulder", "right_elbow", "right"), ("right_elbow", "right_wrist", "right"),
    ("nose", "left_eye", "centre"), ("nose", "right_eye", "centre"),
    ("left_eye", "left_ear", "left"), ("right_eye", "right_ear", "right"),
]
COLOURS = {"left": "#4a90ff", "right": "#ff8a3d", "centre": "#d8d8d8"}
BACKGROUND = "#1e2126"
VIEW_SIZE_MM = 2500        # the view fits this many millimetres, so a standing person fits
# The world axes start at the origin (the main camera) and are this long, with a tick every
# AXIS_TICK_MM; x right, y down, z forward, as the main camera sees it.
AXIS_MM = 1000
AXIS_TICK_MM = 500
AXIS_COLOURS = {"x": "#e5534b", "y": "#57ab5a", "z": "#539bf5"}
LABEL_FONT = ("Consolas", 8)            # fixed width: a label's width follows from its length
CAMERA_FONT = ("Segoe UI", 8)
HELP = ("drag: rotate   scroll: zoom   double-click: reset   dashed / hollow: one camera   "
        "axes: 1 m from the main camera, ticks 0.5 m, y down")

# Where a label may go around its point, in the order tried: right, left, the four diagonals,
# above, below; each at these distances (px) before trying further out.
_DIRECTIONS = np.array([(1, 0), (-1, 0), (1, -1), (1, 1), (-1, -1), (-1, 1), (0, -1), (0, 1)], float)
_DISTANCES = np.array([6, 12, 22, 36, 54, 76, 104, 140, 185], float)
_SX = np.tile(_DIRECTIONS[:, 0], len(_DISTANCES))
_SY = np.tile(_DIRECTIONS[:, 1], len(_DISTANCES))
_D = np.repeat(_DISTANCES, len(_DIRECTIONS))


def place_labels(labels, obstacles, width, height, previous=None, gap=1.0, margin=4.0):
    """Find a spot for every label so that no two labels overlap and none covers an obstacle.

    labels: [(key, (x, y) of its point, (w, h))], in the order they get to choose; obstacles:
    boxes (x0, y0, x1, y1) to keep clear of; previous: {key: (dx, dy)}, where each label sat
    relative to its point last time, tried first so labels do not jump around between frames.
    Returns {key: (x0, y0)}, the top-left corner of each label's box. A label goes near its point
    if there is room, else into the nearest free slot along the left or right edge (the caller
    draws a line to it), and is left out only if neither has room left.
    """
    placed = np.array(obstacles, float).reshape(-1, 4)
    previous = previous or {}
    spots = {}
    for key, (ax, ay), (w, h) in labels:
        x0 = np.where(_SX > 0, ax + _D, np.where(_SX < 0, ax - _D - w, ax - w / 2))
        y0 = np.where(_SY > 0, ay + 0.7 * _D, np.where(_SY < 0, ay - 0.7 * _D - h, ay - h / 2))
        # Slots along the edges, nearest to the point first, on the point's own side first.
        rows = np.arange(margin, height - h - margin + 1, h + 2 * gap)
        rows = rows[np.argsort(np.abs(rows + h / 2 - ay))]
        near, far = (width - w - margin, margin) if ax > width / 2 else (margin, width - w - margin)
        x0 = np.concatenate([x0, np.full(len(rows), near), np.full(len(rows), far)])
        y0 = np.concatenate([y0, rows, rows])
        if key in previous:
            x0 = np.concatenate([[ax + previous[key][0]], x0])
            y0 = np.concatenate([[ay + previous[key][1]], y0])
        x1, y1 = x0 + w, y0 + h
        inside = (x0 >= 0) & (y0 >= 0) & (x1 <= width) & (y1 <= height)
        if len(placed):
            clash = ((x0[:, None] < placed[None, :, 2] + gap) & (x1[:, None] + gap > placed[None, :, 0])
                     & (y0[:, None] < placed[None, :, 3] + gap) & (y1[:, None] + gap > placed[None, :, 1]))
            free = inside & ~clash.any(axis=1)
        else:
            free = inside
        if free.any():
            k = int(np.argmax(free))
            spots[key] = (float(x0[k]), float(y0[k]))
            placed = np.vstack([placed, [x0[k], y0[k], x1[k], y1[k]]])
    return spots


class PoseView:
    """A small 3D viewer on a Tk canvas: drag to orbit, scroll to zoom, double-click to reset.

    Points are in the world frame, the frame of the first calibrated camera: x right, y down,
    z forward, in mm. The view keeps y pointing up, so the person stands upright. The world axes
    are drawn from the origin, and with show_coordinates on, every joint is labelled with its
    name and position in metres; no two pieces of text ever overlap.
    """

    def __init__(self, parent):
        self.canvas = tkinter.Canvas(parent, background=BACKGROUND, highlightthickness=0,
                                     width=320, height=240)
        self.size = (320, 240)
        self.drag_from = None
        self.show_coordinates = False
        # Text items are kept between redraws and only moved or changed: creating a text item
        # costs far more than a line, and remaking ~10 of them made each redraw ~3x slower.
        canvas = self.canvas
        self.title = canvas.create_text(8, 8, anchor="nw", fill="white", font=("Segoe UI", 10, "bold"),
                                        text="3D pose", tags="hud")
        self.summary = canvas.create_text(8, 28, anchor="nw", fill="#c9d1d9", font=("Segoe UI", 9), tags="hud")
        self.error = canvas.create_text(8, 46, anchor="nw", fill="#c9d1d9", font=("Segoe UI", 9), tags="hud")
        self.help = canvas.create_text(8, 232, anchor="sw", fill="#6e7681", font=("Segoe UI", 8), tags="hud",
                                       text=HELP)
        self.texts = {}            # text item -> the text it shows
        self.labels = {}           # label key -> (background box item, text item)
        self.hidden = set()        # keys of labels hidden at the moment
        self.offsets = {}          # label key -> where it sat relative to its point last time
        label_font = tkinter.font.Font(root=canvas, family=LABEL_FONT[0], size=LABEL_FONT[1])
        self.char_width = label_font.measure("0")
        self.line_height = label_font.metrics("linespace")
        self.camera_font = tkinter.font.Font(root=canvas, family=CAMERA_FONT[0], size=CAMERA_FONT[1])
        self.widths = {}           # camera label -> its width in px
        self.reset()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<Double-Button-1>", lambda event: self.reset())
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        # The canvas fills its tab; follow its size instead of being told it.
        self.canvas.bind("<Configure>", self.on_resize)

    def reset(self):
        # Slightly from the side and from above, so depth is visible straight away.
        self.yaw = math.radians(-35)
        self.pitch = math.radians(15)
        self.zoom = 1.0
        self.centre = None

    def on_press(self, event):
        self.drag_from = (event.x, event.y)

    def on_drag(self, event):
        if self.drag_from is None:
            return
        dx, dy = event.x - self.drag_from[0], event.y - self.drag_from[1]
        self.drag_from = (event.x, event.y)
        self.yaw += dx * 0.01
        self.pitch = max(-1.5, min(1.5, self.pitch + dy * 0.01))

    def on_wheel(self, event):
        self.zoom *= 1.1 if event.delta > 0 else 1 / 1.1

    def on_resize(self, event):
        self.size = (event.width, event.height)
        self.canvas.coords(self.help, 8, event.height - 8)

    def set_text(self, item, text):
        # Only touch Tk when the text actually changed.
        if self.texts.get(item) != text:
            self.texts[item] = text
            self.canvas.itemconfig(item, text=text)

    def turn(self, vector):
        # Turn 180 degrees about x so y points up while the frame stays right-handed (a mirror
        # would make orbiting go the wrong way), then orbit. Returns view (right, up, depth).
        x, y, z = vector
        y, z = -y, -z
        cos_a, sin_a = math.cos(self.yaw), math.sin(self.yaw)
        x, z = x * cos_a + z * sin_a, -x * sin_a + z * cos_a
        cos_b, sin_b = math.cos(self.pitch), math.sin(self.pitch)
        y, z = y * cos_b - z * sin_b, y * sin_b + z * cos_b
        return x, y, z

    def project(self, point, scale, cx, cy):
        # Orthographic, around the centre; the returned z is only used to draw far things first.
        x, y, z = self.turn(np.asarray(point, dtype=float) - self.centre)
        return cx + scale * x, cy - scale * y, z

    def draw(self, pose3D, cameras, error_text):
        """pose3D: {joint: (xyz, number of cameras)}; cameras: [(label, position, forward)]."""
        canvas = self.canvas
        canvas.delete("scene")
        width, height = self.size

        # Follow the person smoothly; without a pose, look at the cameras instead.
        if pose3D:
            target = np.mean([xyz for xyz, _ in pose3D.values()], axis=0)
        elif cameras:
            target = np.mean([position for _, position, _ in cameras], axis=0)
        else:
            target = np.zeros(3)
        self.centre = target if self.centre is None else self.centre + 0.15 * (target - self.centre)

        scale = 0.85 * min(width, height) / VIEW_SIZE_MM * self.zoom
        cx, cy = width / 2, height / 2
        dots = []                  # joint and camera dots, which labels must not cover
        requests = []              # labels to place: (key, point, size, text, colour, font)

        def on_screen(x, y):
            return 0 <= x <= width and 0 <= y <= height

        # World axes from the origin, with ticks, and an x / y / z label at each tip.
        ox, oy, _ = self.project(np.zeros(3), scale, cx, cy)
        for k, axis in enumerate("xyz"):
            direction = np.eye(3)[k]
            tx, ty, _ = self.project(direction * AXIS_MM, scale, cx, cy)
            colour = AXIS_COLOURS[axis]
            canvas.create_line(ox, oy, tx, ty, fill=colour, width=2, arrow="last", tags="scene")
            length = math.hypot(tx - ox, ty - oy)
            if length > 1:
                nx, ny = -(ty - oy) / length * 4, (tx - ox) / length * 4      # across the axis
                for mm in range(AXIS_TICK_MM, AXIS_MM, AXIS_TICK_MM):
                    px, py, _ = self.project(direction * mm, scale, cx, cy)
                    canvas.create_line(px - nx, py - ny, px + nx, py + ny, fill=colour, width=2, tags="scene")
            if on_screen(tx, ty):
                requests.append((f"axis {axis}", (tx, ty), self.label_size(axis), axis, colour, LABEL_FONT))

        # A small orientation marker in the bottom-right corner, for when the origin is out of view.
        gx, gy = width - 44, height - 44
        for k, axis in enumerate("xyz"):
            x, y, _ = self.turn(np.eye(3)[k])
            canvas.create_line(gx, gy, gx + 24 * x, gy - 24 * y, fill=AXIS_COLOURS[axis], width=2,
                               arrow="last", tags="scene")
            requests.append((f"marker {axis}", (gx + 30 * x, gy - 30 * y), self.label_size(axis), axis,
                             AXIS_COLOURS[axis], LABEL_FONT))

        for label, position, forward in cameras:
            x0, y0, _ = self.project(position, scale, cx, cy)
            x1, y1, _ = self.project(position + 350 * forward, scale, cx, cy)
            canvas.create_line(x0, y0, x1, y1, fill="#7d8590", width=2, arrow="last", tags="scene")
            canvas.create_oval(x0 - 4, y0 - 4, x0 + 4, y0 + 4, fill="#7d8590", outline="", tags="scene")
            dots.append((x0 - 4, y0 - 4, x0 + 4, y0 + 4))
            if on_screen(x0, y0):
                if label not in self.widths:
                    self.widths[label] = self.camera_font.measure(label)
                size = (self.widths[label] + 4, self.camera_font.metrics("linespace") + 2)
                requests.append((f"camera {label}", (x0, y0), size, label, "#9da5af", CAMERA_FONT))

        screen = {name: self.project(xyz, scale, cx, cy) for name, (xyz, _) in pose3D.items()}
        bones = [(a, b, side) for a, b, side in BONES if a in screen and b in screen]
        bones.sort(key=lambda bone: screen[bone[0]][2] + screen[bone[1]][2])
        for a, b, side in bones:
            single = pose3D[a][1] < 2 or pose3D[b][1] < 2
            canvas.create_line(screen[a][0], screen[a][1], screen[b][0], screen[b][1],
                               fill=COLOURS[side], width=3, dash=(4, 3) if single else None, tags="scene")
        for name in sorted(screen, key=lambda n: screen[n][2]):
            x, y, _ = screen[name]
            fused = pose3D[name][1] >= 2
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, outline="white", width=1,
                               fill="white" if fused else BACKGROUND, tags="scene")
            dots.append((x - 4, y - 4, x + 4, y + 4))
        if self.show_coordinates:
            # Top to bottom, so neighbouring joints' labels tend to stack in order.
            for name in sorted(screen, key=lambda n: screen[n][1]):
                x, y, _ = screen[name]
                if on_screen(x, y):
                    px, py, pz = pose3D[name][0] / 1000.0
                    text = f"{name} ({px:.2f}, {py:.2f}, {pz:.2f}) m"
                    requests.append((f"joint {name}", (x, y), self.label_size(text), text, "#e6edf3", LABEL_FONT))

        fused_count = sum(1 for _, count in pose3D.values() if count >= 2)
        if pose3D:
            summary = f"{len(pose3D)} joints, {fused_count} seen by 2+ cameras"
        else:
            summary = "no 3D pose (press Start; joints need depth and a calibrated camera)"
        self.set_text(self.summary, summary)
        self.set_text(self.error, error_text)
        self.draw_labels(requests, dots, width, height)
        canvas.tag_raise("label")
        canvas.tag_raise("hud")    # the text stays on top of the newly drawn scene

    def label_size(self, text):
        # Box around a label in the fixed-width label font, with a little padding.
        return len(text) * self.char_width + 4, self.line_height + 2

    def draw_labels(self, requests, dots, width, height):
        # Place every label so that no text overlaps other text (the header lines included) or
        # covers a dot, then move each label's kept text item there; a label far from its point
        # gets a thin line to it.
        canvas = self.canvas
        hud = [canvas.bbox(item) for item in (self.title, self.summary, self.error, self.help)]
        obstacles = [box for box in hud if box] + dots
        # The corner marker's own x / y / z first, in the corner; then the corner is kept clear
        # for everything else.
        marker = [(key, point, size) for key, point, size, *_ in requests if key.startswith("marker")]
        spots = place_labels(marker, obstacles, width, height, self.offsets)
        obstacles += [(x0, y0, x0 + w, y0 + h) for key, _, (w, h) in marker if key in spots
                      for x0, y0 in [spots[key]]]
        obstacles.append((width - 88, height - 88, width, height))
        spots.update(place_labels([(key, point, size) for key, point, size, *_ in requests
                                   if not key.startswith("marker")], obstacles, width, height, self.offsets))
        used = set()
        for key, (ax, ay), (w, h), text, colour, font in requests:
            if key not in spots:
                continue
            x0, y0 = spots[key]
            self.offsets[key] = (x0 - ax, y0 - ay)
            used.add(key)
            if key not in self.labels:
                box = canvas.create_rectangle(0, 0, 1, 1, fill=BACKGROUND, outline="#3a3f46", tags="label")
                item = canvas.create_text(0, 0, anchor="nw", font=font, fill=colour, tags="label")
                self.labels[key] = (box, item)
            box, item = self.labels[key]
            canvas.coords(box, x0, y0, x0 + w, y0 + h)
            canvas.coords(item, x0 + 2, y0 + 1)
            self.set_text(item, text)
            if key in self.hidden:
                self.hidden.discard(key)
                canvas.itemconfig(box, state="normal")
                canvas.itemconfig(item, state="normal")
            # Far from its point: a line from the point to the nearest spot on the label's box.
            nx, ny = min(max(ax, x0), x0 + w), min(max(ay, y0), y0 + h)
            if math.hypot(nx - ax, ny - ay) > 9 and not key.startswith("marker"):
                canvas.create_line(ax, ay, nx, ny, fill="#6e7681", tags="scene")
        for key, (box, item) in self.labels.items():
            if key not in used and key not in self.hidden:
                self.hidden.add(key)
                canvas.itemconfig(box, state="hidden")
                canvas.itemconfig(item, state="hidden")
                self.offsets.pop(key, None)
