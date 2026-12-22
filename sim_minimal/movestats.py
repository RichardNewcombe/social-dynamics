"""
Per-particle movement statistics from exponential moving averages, updated
every step with no stored trajectories. Window W steps (weight a = 1/W).

For each particle, using its unwrapped position u (so wrapping round the
torus doesn't count as movement):
    m  <- m + a (u - m)              moving-average position
    v  <- v + a (|u - m|^2 - v)      moving average of squared distance from m
    s  <- s + a (|du| - s)           moving-average step length

Measures (MODES):
    spread       sqrt(v): RMS distance from the moving-average position
    confinement  sqrt(v) / (s W): spread relative to the distance it could
                 cover in W steps; ~0 jittering in place, ~1 moving straight
    speed        s: average step length
"""

import numpy as np
from numba import njit

MODES = ('spread', 'confinement', 'speed')


@njit(cache=True)
def _update(u, m, v, s, old, new, a):
    for i in range(u.shape[0]):
        dx = new[i, 0] - old[i, 0]
        dy = new[i, 1] - old[i, 1]
        dx -= np.round(dx)
        dy -= np.round(dy)
        u[i, 0] += dx
        u[i, 1] += dy
        m[i, 0] += a * (u[i, 0] - m[i, 0])
        m[i, 1] += a * (u[i, 1] - m[i, 1])
        ex = u[i, 0] - m[i, 0]
        ey = u[i, 1] - m[i, 1]
        v[i] += a * (ex * ex + ey * ey - v[i])
        s[i] += a * (np.sqrt(dx * dx + dy * dy) - s[i])


class MoveStats:
    def __init__(self, pos, window=200):
        self.window = window
        self.reset(pos)

    def reset(self, pos):
        n = pos.shape[0]
        self.u = pos.astype(np.float64).copy()
        self.m = self.u.copy()
        self.v = np.zeros(n)
        self.s = np.zeros(n)
        self.steps = 0

    def update(self, old, new):
        _update(self.u, self.m, self.v, self.s, old, new, 1.0 / self.window)
        self.steps += 1

    def value(self, mode):
        spread = np.sqrt(self.v)
        if mode == 'spread':
            return spread
        if mode == 'confinement':
            return spread / np.maximum(self.s * self.window, 1e-12)
        return self.s


# Viridis colour map (polynomial fit), t in [0, 1] -> RGB
_VIRIDIS = np.array([
    [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
    [0.1050930431085774, 1.404613529898575, 1.384590162594685],
    [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
    [-4.634230498983486, -5.799100973351585, -19.33244095627987],
    [6.228269936347081, 14.17993336680509, 56.69055260068105],
    [4.776384997670288, -13.74514537774601, -65.35303263337234],
    [-5.435455855934631, 4.645852612178535, 26.3124352495832],
])


def colormap(t):
    t = np.clip(t, 0.0, 1.0)[:, None]
    c = _VIRIDIS[6]
    for k in range(5, -1, -1):
        c = _VIRIDIS[k] + t * c
    return np.clip(c, 0.0, 1.0).astype(np.float32)


def colors_for(values, mode):
    """Map a measure to colours. Confinement uses a linear scale from 0 to
    its 98th percentile; the others use a log scale stretched over the
    2nd-98th percentiles. Returns (colours, lo, hi)."""
    if mode == 'confinement':
        lo, hi = 0.0, max(float(np.percentile(values, 98)), 1e-9)
        return colormap(values / hi), lo, hi
    lv = np.log10(np.maximum(values, 1e-12))
    lo, hi = np.percentile(lv, [2, 98])
    t = (lv - lo) / max(hi - lo, 1e-9)
    return colormap(t), 10 ** lo, 10 ** hi
