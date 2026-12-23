"""The target ring, random starts, and measures of how ring-like a state is.
Turning, mirroring, moving or resizing the ring never counts as an error."""

import numpy as np
from scipy.spatial import cKDTree

RADIUS, HOLE = 0.3, 0.6      # outer radius; inner radius as a fraction of it


def ring(n):
    """n evenly spread points in a ring, and their mean spacing."""
    r = np.random.default_rng(0)
    c = r.uniform(-1, 1, (60 * n, 2))
    q = np.linalg.norm(c, axis=1)
    c = c[(q < 1) & (q > HOLE)][:12 * n]
    keep, d = [0], np.linalg.norm(c - c[0], axis=1)
    while len(keep) < n:                       # always the farthest from the rest
        keep.append(d.argmax())
        d = np.minimum(d, np.linalg.norm(c - c[keep[-1]], axis=1))
    x = 0.5 + RADIUS * c[keep]
    return x, cKDTree(x).query(x, k=2)[0][:, 1].mean()


def scattered(rng, n):
    """Uniformly random positions in a disc a little larger than the ring."""
    q, a = 1.15 * RADIUS * rng.random(n) ** 0.5, 2 * np.pi * rng.random(n)
    return 0.5 + np.c_[q * np.cos(a), q * np.sin(a)]


def size(x):
    return np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean())


def _fit(x, target):
    z, w = (x - x.mean(0)) @ [1, 1j], (target - target.mean(0)) @ [1, 1j]
    return max(((np.vdot(q, z), q) for q in (w, w.conj())), key=lambda p: abs(p[0])) + (z,)


def match(x, target):
    """1 = every particle in its place in the best-fitting ring, 0 = unrelated."""
    c, w, z = _fit(x, target)
    return abs(c) / np.sqrt((abs(z) ** 2).sum() * (abs(w) ** 2).sum())


def places(x, target):
    """Each particle's place in the best-turned ring, at the state's own size."""
    c, w, z = _fit(x, target)
    y = w * c / abs(c) * np.sqrt((abs(z) ** 2).mean() / (abs(w) ** 2).mean())
    return np.c_[y.real, y.imag] + x.mean(0)


def match_loss(x, target):
    """1 - match^2 and its gradient."""
    c, w, z = _fit(x, target)
    sw, sz = (abs(w) ** 2).sum(), (abs(z) ** 2).sum()
    g = -2 * (c * w / (sz * sw) - abs(c) ** 2 * z / (sz * sz * sw))
    return 1 - abs(c) ** 2 / (sz * sw), np.c_[g.real, g.imag]


def spacing_loss(x, target, nbrs, spacing):
    """Mean squared error in the distances to the target neighbours, in
    spacings, at the best overall size; and its gradient."""
    e = x[nbrs] - x[:, None]
    d = np.maximum(np.linalg.norm(e, axis=2), 1e-9)
    want = np.linalg.norm(target[nbrs] - target[:, None], axis=2)
    s = (d * want).sum() / (d * d).sum()
    r, m = s * d - want, d.size * spacing ** 2
    f = (2 * s * r / d / m)[..., None] * e
    g = -f.sum(1)
    np.add.at(g, nbrs, f)
    return (r * r).sum() / m, g
