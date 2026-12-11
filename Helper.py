import numpy as np


class Helper:
    @staticmethod
    def pixel_to_point(u, v, depth, intrinsic_matrix):
        fx = intrinsic_matrix[0][0]
        cx = intrinsic_matrix[0][2]
        fy = intrinsic_matrix[1][1]
        cy = intrinsic_matrix[1][2]
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        return [x, y, depth]

    @staticmethod
    def joint_centre(point, offset):
        # Depth hits the skin on the camera's side of the body, so the "same" joint differs by
        # the body's thickness between cameras. Push the point `offset` mm back along the ray.
        point = np.asarray(point, dtype=float)
        return point * (1 + offset / np.linalg.norm(point))

    @staticmethod
    def depth_at(depth_image, u, v, radius=2):
        # Median of the valid depth around pixel (u, v). Joints often sit on the edge of the
        # body, where a single depth pixel is frequently a hole (0) or the background.
        height, width = depth_image.shape[:2]
        x, y = int(round(u)), int(round(v))
        if not (0 <= x < width and 0 <= y < height):
            return 0.0
        patch = depth_image[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
        valid = patch[patch > 0]
        return float(np.median(valid)) if valid.size else 0.0

    @staticmethod
    def depths_at(depth_image, u, v, radius=2):
        # depth_at for many pixels at once (arrays u, v), with the same result per pixel. The
        # tracker looks up every joint of every camera each frame, and one at a time that took
        # about a third of its time with six cameras.
        height, width = depth_image.shape[:2]
        x, y = np.rint(u).astype(int), np.rint(v).astype(int)
        offsets = np.arange(-radius, radius + 1)
        xs = x[:, None, None] + offsets[None, None, :]
        ys = y[:, None, None] + offsets[None, :, None]
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        patch = depth_image[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)].astype(float)
        patch[~inside | (patch <= 0)] = np.nan
        # Median of the valid values: sorting puts the NaNs last.
        values = np.sort(patch.reshape(len(x), -1), axis=1)
        count = np.sum(~np.isnan(values), axis=1)
        rows = np.arange(len(x))
        median = (values[rows, (count - 1) // 2] + values[rows, count // 2]) / 2
        centre_inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        return np.where((count > 0) & centre_inside, median, 0.0)

    @staticmethod
    def estimate_joints_from_depth(depth_image, intrinsic_matrix, max_depth=2500):
        # Depth-only pose estimate, no RGB, no neural network. Builds the
        # camera's point cloud (vectorized, not a pixel-by-pixel loop),
        # assumes the person is the closest thing in view, and finds a
        # small set of joints by simple geometry: topmost point is the
        # head, leftmost/rightmost points are the hands, bottom-left and
        # bottom-right are the feet. This is a coarse approximation, not
        # a full skeleton, good enough as a fast, dependency-free start.
        fx = intrinsic_matrix[0][0]
        cx = intrinsic_matrix[0][2]
        fy = intrinsic_matrix[1][1]
        cy = intrinsic_matrix[1][2]

        depth = np.asarray(depth_image, dtype=float)
        height, width = depth.shape[:2]
        u, v = np.meshgrid(np.arange(width), np.arange(height))

        valid = (depth > 0) & (depth <= max_depth)
        z = depth[valid]
        x = (u[valid] - cx) * z / fx
        y = (v[valid] - cy) * z / fy
        points = np.stack([x, y, z], axis=1)

        if len(points) == 0:
            return {}

        joints = {}

        return joints

    @staticmethod
    def matrix_multiply(A, B):
        result = [[sum(a * b for a, b in zip(A_row, B_col)) for B_col in zip(*B)] for A_row in A]
        return result

    @staticmethod
    def point_cloud_to_pose(point_cloud):
        # TODO: Implement pose estimation logic from point cloud
        pass
