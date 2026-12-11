import math

import numpy as np

# Per-camera tints (BGR) for "colour by camera", in the order the cameras are passed in.
TINTS = [(80, 80, 255), (255, 190, 80), (110, 230, 110), (60, 200, 255), (255, 110, 200), (200, 200, 200)]


def orbit_view(yaw, pitch, zoom, pivot):
    """A viewing camera that starts as the main camera (at the origin, looking along +z) and is
    turned round `pivot`: `yaw` radians about the vertical (the main camera's y axis), `pitch`
    radians up or down (positive looks from above), and `zoom` times closer to the pivot.
    Returns (R, C): a world point X is at R @ (X - C) in the viewing camera's frame."""
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cos_p, sin_p = math.cos(-pitch), math.sin(-pitch)
    turn_y = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
    turn_p = np.array([[1, 0, 0], [0, cos_p, -sin_p], [0, sin_p, cos_p]])
    axes = turn_y @ turn_p                              # the viewing camera's axes in the world
    pivot = np.asarray(pivot, float)
    return axes.T, pivot - axes @ pivot / zoom


class CombinedView:
    """Every calibrated camera's depth fused into one coloured point cloud, seen through the
    main camera (the world origin), or orbiting round the person like the 3D skeleton view.

    Each depth pixel (every `step`-th, to keep it fast) becomes a 3D point in the world frame,
    coloured from its own camera's colour image, and is projected into the viewing camera with
    a z-buffer, so the nearest surface wins. Seen from the main camera, the other cameras fill in
    where it has no depth (holes, edges, shadows); turned away from it, they show what the main
    camera cannot see. With "colour by camera" on, misaligned surfaces show where a
    calibration is off.

    Drag to orbit, scroll to zoom, double-click to go back to the main camera's own view.
    """

    def __init__(self, step=2, depth_bias=30.0):
        self.step = step
        # A point from another camera only covers the main camera's own surface when it is at
        # least this much (mm) nearer. Without it, the same surface seen by two cameras that
        # disagree by a few mm turns into speckle of whichever happens to be nearer.
        self.depth_bias = depth_bias
        self.grids = {}
        self.drag_from = None
        self.reset()

    # --- orbiting, with the same controls as the 3D skeleton view
    def attach(self, widget):
        widget.bind("<ButtonPress-1>", self.on_press)
        widget.bind("<B1-Motion>", self.on_drag)
        widget.bind("<MouseWheel>", self.on_wheel)
        widget.bind("<Double-Button-1>", lambda event: self.reset())

    def reset(self):
        # Back to the main camera's own view.
        self.yaw = self.pitch = 0.0
        self.zoom = 1.0
        self.pivot = None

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

    def orbiting(self):
        return self.yaw != 0.0 or self.pitch != 0.0 or self.zoom != 1.0

    def view(self, target):
        """The viewing camera for render(): None for the main camera's own view, else (R, C)
        orbiting round `target` (the person), which it follows smoothly as they move."""
        target = np.asarray(target, float)
        self.pivot = target if self.pivot is None else self.pivot + 0.15 * (target - self.pivot)
        return orbit_view(self.yaw, self.pitch, self.zoom, self.pivot) if self.orbiting() else None

    @staticmethod
    def default_pivot(depth):
        # Without a person: the median depth in the middle of the main camera's image, on its axis.
        height, width = depth.shape[:2]
        centre = depth[height // 3:2 * height // 3:4, width // 3:2 * width // 3:4]
        valid = centre[centre > 0]
        return np.array([0.0, 0.0, float(np.median(valid)) if valid.size else 2500.0])

    # --- rendering
    def grid(self, shape):
        # Pixel coordinates of the subsampled image, flattened; cached per image size.
        if shape not in self.grids:
            v, u = np.mgrid[0:shape[0]:self.step, 0:shape[1]:self.step]
            self.grids[shape] = (u.ravel().astype(np.float32), v.ravel().astype(np.float32))
        return self.grids[shape]

    def render(self, views, main, tint=False, view=None):
        """views: [(colour BGR, depth mm, K, R, t)] of calibrated cameras, world = R @ p + t;
        main: index in views of the main camera; view: None for the main camera's own view, or
        (R, C) from orbit_view(). Returns (BGR image, cameras that added points). The image is
        the main camera's size divided by `step`, through the main camera's lens."""
        # Everything in float32. Mixing in float64 (numpy intrinsics are float64) would round
        # the z-buffer differently from the depths compared against it, and a pixel whose
        # nearest point then fails the comparison stays black.
        main_colour, _, K_main, _, _ = views[main]
        K_main = np.asarray(K_main, np.float32)
        height, width = main_colour.shape[0] // self.step, main_colour.shape[1] // self.step
        fx, fy = K_main[0, 0] / self.step, K_main[1, 1] / self.step
        cx, cy = K_main[0, 2] / self.step, K_main[1, 2] / self.step
        R_view, C_view = (np.eye(3), np.zeros(3)) if view is None else view
        R_view, C_view = np.asarray(R_view, np.float32), np.asarray(C_view, np.float32)

        pixels, tests, colours, used = [], [], [], 0
        for index, (colour, depth, K, R, t) in enumerate(views):
            K = np.asarray(K, np.float32)
            u, v = self.grid(depth.shape[:2])
            z = depth[::self.step, ::self.step].ravel().astype(np.float32)
            keep = np.flatnonzero(z > 0)       # indices into the subsampled image
            z = z[keep]
            bias = 0.0 if index == main else self.depth_bias
            if view is None and index == main and len(u) == width * height:
                # The main camera's own points land back on their own pixels.
                target, test = keep, z
            else:
                # Points as a 3 x N matrix: one BLAS call moves them into the viewing camera.
                points = np.stack([(u[keep] - K[0, 2]) * (z / K[0, 0]), (v[keep] - K[1, 2]) * (z / K[1, 1]), z])
                to_view = R_view @ np.asarray(R, np.float32)
                offset = R_view @ (np.asarray(t, np.float32) - C_view)
                seen = to_view @ points + offset[:, None]
                front = seen[2] > 1.0          # in front of the viewing camera
                distance = np.maximum(seen[2], 1.0)
                x = np.rint(fx * seen[0] / distance + cx).astype(np.int32)
                y = np.rint(fy * seen[1] / distance + cy).astype(np.int32)
                inside = np.flatnonzero(front & (x >= 0) & (x < width) & (y >= 0) & (y < height))
                target, test, keep = y[inside] * width + x[inside], seen[2, inside] + bias, keep[inside]
            if not len(keep):
                continue
            used += 1
            point_colours = np.take(np.ascontiguousarray(colour[::self.step, ::self.step]).reshape(-1, 3), keep, axis=0)
            if tint:
                point_colours = point_colours // 2 + np.array(TINTS[index % len(TINTS)], np.uint8) // 2
            pixels.append(target)
            tests.append(test)
            colours.append(point_colours)

        image = np.zeros((height, width, 3), np.uint8)
        if not pixels:
            return image, 0
        pixels, colours = np.concatenate(pixels), np.concatenate(colours)
        tests = np.concatenate(tests).astype(np.float32, copy=False)   # the z-buffer's own type
        # z-buffer: the nearest point per pixel wins.
        nearest = np.full(height * width, np.inf, np.float32)
        np.minimum.at(nearest, pixels, tests)
        win = np.flatnonzero(tests <= nearest[pixels])
        # Copy the colours as single 3-byte items: ~3x faster than (N, 3) uint8 rows.
        pixel3 = np.dtype((np.void, 3))
        image.reshape(-1).view(pixel3)[pixels[win]] = np.ascontiguousarray(colours[win]).view(pixel3).reshape(-1)
        if view is not None:
            # Seen from elsewhere, neighbouring points spread apart and leave holes that show
            # what is behind a surface (~20% of the image). Draw every point as 2 x 2 pixels
            # instead: each pixel takes the nearest of itself and its left, upper and upper-left
            # neighbours -- the same result as splatting every point, for a fraction of the work.
            nearest = nearest.reshape(height, width)
            closest, splatted = nearest.copy(), image.copy()
            for dy, dx in ((0, 1), (1, 0), (1, 1)):
                region = (slice(dy, None), slice(dx, None))
                source = (slice(None, height - dy), slice(None, width - dx))
                closer = nearest[source] < closest[region]
                closest[region][closer] = nearest[source][closer]
                splatted[region][closer] = image[source][closer]
            image = splatted
        return image, used
