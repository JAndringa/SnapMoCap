import math
from collections import deque

import numpy as np


def kabsch(source, target, weights=None):
    # Weighted Kabsch: best-fit rotation + translation with target ~ R @ source + t.
    w = np.ones(len(source)) if weights is None else np.asarray(weights, dtype=float)
    w_sum = w.sum()
    centroid_source = (w[:, None] * source).sum(axis=0) / w_sum
    centroid_target = (w[:, None] * target).sum(axis=0) / w_sum
    H = ((source - centroid_source) * w[:, None]).T @ (target - centroid_target)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R, centroid_target - R @ centroid_source


def ransac(source, target, threshold, iterations=200, seed=0, score_on=500):
    # Fit on 3 random matches at a time and keep the largest set that agrees with one fit.
    # This removes depth that hit the background and joints matched to the wrong person.
    # All hypotheses are solved and scored at once, in batched NumPy rather than a Python loop:
    # with several cameras calibrating together, a loop would starve the UI thread. They are
    # scored on a random subset of `score_on` matches; only the winner is checked against all.
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(source), size=(iterations, 3))
    S, T = source[sample], target[sample]                              # (iterations, 3, 3)
    S_centred = S - S.mean(axis=1, keepdims=True)
    T_centred = T - T.mean(axis=1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.swapaxes(S_centred, 1, 2) @ T_centred)  # batched 3x3 SVDs
    R = np.swapaxes(Vt, 1, 2) @ np.swapaxes(U, 1, 2)
    reflected = np.linalg.det(R) < 0
    Vt[reflected, -1, :] *= -1
    R[reflected] = np.swapaxes(Vt[reflected], 1, 2) @ np.swapaxes(U[reflected], 1, 2)
    t = T.mean(axis=1) - (R @ S.mean(axis=1)[:, :, None])[:, :, 0]
    subset = rng.choice(len(source), min(len(source), score_on), replace=False)
    residual = np.linalg.norm(R @ source[subset].T + t[:, :, None] - target[subset].T[None], axis=1)
    best = np.argmax((residual < threshold).sum(axis=1))
    return np.linalg.norm((R[best] @ source.T).T + t[best] - target, axis=1) < threshold


def rotation_difference_deg(R_a, R_b):
    cos = (np.trace(R_a.T @ R_b) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class CalibrationEstimate:
    """Collects matched joints for one camera and decides when its pose has converged.

    A match is (the joint in this camera's frame, the same joint in the world frame, weight).
    Every `refit_interval` seconds the pose is refitted: RANSAC, then weighted Kabsch on the
    matches RANSAC keeps. It counts as converged once all of these hold:

      * RANSAC keeps at least `min_inliers` matches;
      * the kept world points spread at least `min_spread` mm (standard deviation) along their
        second principal direction, so they are not nearly on one line, which would leave
        the rotation about that line unobservable;
      * the fit moved less than `stable_rotation` degrees and `stable_translation` mm over the
        last `stable_seconds`.

    The residual is deliberately not a criterion: a degenerate fit can report ~0 mm.
    """

    def __init__(self, min_inliers=40, min_spread=50.0, stable_rotation=0.2,
                 stable_translation=5.0, stable_seconds=0.5, inlier_threshold=100.0,
                 refit_interval=0.1, max_matches=4000):
        self.min_inliers = min_inliers
        self.min_spread = min_spread
        self.stable_rotation = stable_rotation
        self.stable_translation = stable_translation
        self.stable_seconds = stable_seconds
        self.inlier_threshold = inlier_threshold
        self.refit_interval = refit_interval
        self.source = deque(maxlen=max_matches)
        self.target = deque(maxlen=max_matches)
        self.weights = deque(maxlen=max_matches)
        self.history = deque()          # (time, R, t) of recent fits
        self.R = None
        self.t = None
        self.error = None
        self.inliers = 0
        self.converged = False
        self.started = None
        self.finished = None
        self.last_fit = None
        self.status = "waiting for a person seen by this camera and a calibrated one"

    def add(self, source_points, target_points, weights, now):
        for source, target, weight in zip(source_points, target_points, weights):
            self.source.append(np.asarray(source, dtype=float))
            self.target.append(np.asarray(target, dtype=float))
            self.weights.append(float(weight))
        if self.started is None and len(self.source):
            self.started = now

    def fit(self):
        """RANSAC, then weighted Kabsch on the matches it keeps. Returns (R, t, weighted RMS
        error in mm, matches kept, their world points), or None with fewer than 3 kept."""
        source, target, w = np.array(self.source), np.array(self.target), np.array(self.weights)
        inliers = ransac(source, target, self.inlier_threshold)
        # Refine: refit on the inliers and pick them again from that fit. The result then barely
        # depends on which near-best RANSAC hypothesis won, so successive fits stay steady.
        for _ in range(2):
            if inliers.sum() < 3:
                break
            R, t = kabsch(source[inliers], target[inliers], w[inliers])
            inliers = np.linalg.norm((R @ source.T).T + t - target, axis=1) < self.inlier_threshold
        kept = int(inliers.sum())
        if kept < 3:
            return None
        R, t = kabsch(source[inliers], target[inliers], w[inliers])
        fitted = (R @ source[inliers].T).T + t
        error = float(np.sqrt(np.sum(w[inliers] * np.sum((fitted - target[inliers]) ** 2, axis=1))
                              / w[inliers].sum()))
        return R, t, error, kept, target[inliers]

    def elapsed(self, now):
        end = self.finished if self.finished is not None else now
        return 0.0 if self.started is None else end - self.started

    def update(self, now):
        # Refit if one is due. Returns True once converged.
        if self.converged:
            return True
        if len(self.source) < 3 or (self.last_fit is not None and now - self.last_fit < self.refit_interval):
            return False
        self.last_fit = now

        fit = self.fit()
        if fit is None:
            return False
        R, t, error, kept, kept_targets = fit
        self.R, self.t, self.inliers, self.error = R, t, kept, error

        # Keep exactly one fit at or beyond the edge of the stability window.
        self.history.append((now, R, t))
        while len(self.history) > 1 and now - self.history[1][0] >= self.stable_seconds:
            self.history.popleft()

        if kept < self.min_inliers:
            self.status = f"collecting: {kept} of {self.min_inliers} matches"
            return False
        spread = np.linalg.svd(kept_targets - kept_targets.mean(axis=0), compute_uv=False)
        if spread[1] / math.sqrt(kept) < self.min_spread:
            self.status = "move around: the matches are almost on a line"
            return False
        spans_window = now - self.history[0][0] >= self.stable_seconds
        stable = spans_window and all(
            rotation_difference_deg(R, R_old) < self.stable_rotation
            and np.linalg.norm(t - t_old) < self.stable_translation
            for _, R_old, t_old in self.history)
        if not stable:
            self.status = f"settling: {self.elapsed(now):.1f} s"
            return False

        self.converged = True
        self.finished = now
        self.status = f"calibrated in {self.elapsed(now):.1f} s ({self.error:.0f} mm)"
        return True
