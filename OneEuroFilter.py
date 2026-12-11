import math

import numpy as np


class OneEuroFilter:
    """One-Euro filter (Casiez, Roussel & Vogel, CHI 2012) for one 3D point.

    Smooths hard while the point is still and less as it moves faster, so jitter disappears
    without the pose lagging behind quick movements. Each axis is filtered separately.

    min_cutoff: cutoff frequency in Hz while still; lower is smoother.
    beta: how fast the cutoff rises with speed, in Hz per mm/s; higher means less lag.
    d_cutoff: cutoff in Hz for the speed estimate itself, so noise doesn't look like motion.
    """

    def __init__(self, min_cutoff=1.0, beta=0.005, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        # x: the new measurement, t: its time in seconds. Returns the smoothed point.
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = t - self.t
        if dt <= 0:
            return self.x
        speed = (x - self.x) / dt
        self.dx = self.dx + self.alpha(self.d_cutoff, dt) * (speed - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        self.x = self.x + self.alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x
