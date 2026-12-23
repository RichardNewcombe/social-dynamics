"""
The solved rings as a live world, for the viewer (python -m sim_shapes --rings).

Same rule as sim_minimal, on an open plane: per preference, follow whoever has
the highest value among the nearest particles ('original'), or a softmax blend
of them ('softmax', the way the values were trained). Pulls and pushes only:
nobody knows a distance, a place or a ring.

The table of preference values is fixed. Every reset changes only positions.
"""

import numpy as np
from numba import njit

from sim_shapes.core import World
from . import target as T
from .rule import _nearest
from .verify import load

RINGS = {                      # name: (solved values, what the viewer calls it)
    'build_22_21_3': '22 particles, 3 preferences',
    'build_22_21_6': '22 particles, 6 preferences',
    'build_30_21_6': '30 particles, 6, each sees 21',
    'build_30_21_12': '30 particles, 12, each sees 21',
    'build_60_45_12': '60 particles, 12 preferences',
    'hold_200_21_12': '200 particles, 12 (only holds)',
}
SHARP = ('build_22_21_3', 'build_30_21_6', 'build_30_21_12')   # work under the original rule
RULES = ('original', 'softmax')
MAX_COPIES = 10
APART = 2.4                    # distance between separate groups; a ring is 0.6 wide
STEP = 0.05                    # step size, in particle spacings


@njit(cache=True)
def _pull(x, p, who, tau):
    """Each particle's move. tau = 0: one leader per preference."""
    n, dims = p.shape
    e = np.exp((p - p.max()) / tau) if tau > 0 else p
    out = np.zeros((n, 2))
    for i in range(n):
        for k in range(dims):
            lead, total, fx, fy = who[i, 0], 0.0, 0.0, 0.0
            for j in who[i]:
                if tau > 0:
                    total += e[j, k]
                elif p[j, k] > p[lead, k]:
                    lead = j
            for j in (who[i] if tau > 0 else np.array([lead])):
                dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                w = p[j, k] * (e[j, k] / total if tau > 0 else 1.0)
                w /= max(np.sqrt(dx * dx + dy * dy), 1e-12)
                fx += w * dx
                fy += w * dy
            out[i, 0] += p[i, k] * fx
            out[i, 1] += p[i, k] * fy
    return out


class RingWorld(World):
    """`values` drive the motion. `prefs` is only for display: each particle's
    place in the target ring, scaled to [-1, 1]."""

    def __init__(self, name='build_22_21_3', copies=1, separate=True, seed=0):
        self.n_copies, self.separate, self.strangers = copies, separate, 0
        self.load(name, seed)

    def load(self, name, seed=None):
        self.name = name
        self.one, self.ring, self.spacing, self.trained, self.tau = load(name)
        self.n_nbr = self.trained            # how many neighbours each particle sees
        self.rule = 'original' if name in SHARP else 'softmax'
        self.reset(seed=seed)

    def reset(self, dim=None, seed=None):
        """New random positions. Growing the number of copies needs a reset."""
        self.dim = 2
        if seed is not None or not hasattr(self, 'rng'):
            self.rng = np.random.default_rng(seed or 0)
        c, n = self.n_copies, len(self.ring)
        self.group = np.repeat(np.arange(c), n)
        self.values = np.tile(self.one, (c, 1))
        self.prefs = np.tile((self.ring - self.ring.mean(0)) / T.RADIUS, (c, 1))
        self.pos = self._start()
        self.n_nbr = min(self.n_nbr, c * n - 1)
        self.steps = 0

    def _start(self):
        c, n = self.n_copies, len(self.ring)
        if self.name.startswith('hold'):           # trained to repair, not to build
            x = [self.ring + self.rng.normal(0, 0.5 * self.spacing, (n, 2)) for _ in range(c)]
        elif self.separate:
            x = [T.scattered(self.rng, n) for _ in range(c)]
        else:                                      # one crowd, equally dense
            return 0.5 + np.sqrt(c) * (T.scattered(self.rng, c * n) - 0.5)
        wide = int(np.ceil(np.sqrt(c)))
        at = np.stack([np.arange(c) % wide, np.arange(c) // wide], 1) * APART
        return np.concatenate(x) + np.repeat(at, n, 0)

    def nearest(self, k):
        if len(self.pos) > 300:
            return super().nearest(k)
        out = np.empty((len(self.pos), k), np.int64)
        _nearest(self.pos, out)                    # quicker for small numbers
        return out

    def step(self):
        n, p = len(self.pos), self.values
        who = self.nearest(self.n_nbr)
        if self.strangers:
            who = np.c_[who, self.rng.integers(0, n, (n, self.strangers))]
        tau = 0.0 if self.rule == 'original' else self.tau
        self.pos = self.pos + STEP * self.spacing * _pull(self.pos, p, who, tau)
        self.steps += 1

    def scatter(self, share=1 / 3):
        """Throw a random share of each group around within the group."""
        for c in range(self.n_copies):
            mine = np.nonzero(self.group == c)[0]
            x = self.pos[mine]
            hit = self.rng.random(len(mine)) < share
            r = self.rng.uniform(-1.5, 1.5, (hit.sum(), 2)) * T.size(x)
            self.pos[mine[hit]] = x.mean(0) + r

    def matches(self):
        """Per group: 1 = a perfect ring."""
        return np.array([T.match(self.pos[self.group == c], self.ring)
                         for c in range(self.n_copies)])

    def misfit(self):
        return 1 - self.matches().mean()

    def copies(self):
        good = np.nonzero(self.matches() > 0.95)[0]
        labels = np.full(len(self.pos), -1)
        for a, c in enumerate(good):
            labels[self.group == c] = a
        return labels, np.full(len(good), len(self.ring))
