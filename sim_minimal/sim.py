"""
Minimal 2D social-dynamics simulation: the default mode of sim_2d_exp only.

Bit-identical to sim_2d_exp with its default params (see verify.py).

Each particle has a K-dim preference vector (fixed in this mode). Every step,
for each dimension k, a particle finds which of its nearest neighbours has
the highest preference in k, and moves toward it, weighted by
    own_pref[k] * that_neighbour's_pref[k]
(positive -> attraction, negative -> repulsion). Space is a periodic unit square.
"""

import numpy as np
from scipy.spatial import cKDTree

N = 2000          # particles
K = 3             # preference dimensions
N_NBR = 21        # nearest neighbours considered
STEP_SIZE = 0.005
SEED = 42


def init(seed=SEED, n=N):
    """Initial positions (n, 2) float64 and preferences (n, K) float32."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1, (n, 2))
    prefs = rng.uniform(-1, 1, (n, K)).astype(np.float32)
    return pos, prefs


def step(pos, prefs):
    """Advance one step; returns new positions."""
    # Nearest neighbours on the torus (column 0 is the particle itself).
    # The % keeps cKDTree happy if a position rounded up to exactly 1.0.
    q = pos % 1.0
    _, ids = cKDTree(q, boxsize=1.0).query(q, k=N_NBR + 1, workers=-1)
    nbrs = ids[:, 1:]

    # For each dim, the neighbour with the highest preference in that dim.
    best = np.take_along_axis(nbrs, prefs[nbrs].argmax(axis=1), axis=1)  # (N, K)

    # Unit vector toward each best neighbour (shortest way round the torus).
    d = pos[best] - pos[:, None, :]                                     # (N, K, 2)
    d -= np.round(d)
    dist = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])[..., None]
    unit = d / np.maximum(dist, 1e-12)

    # Compatibility = own pref * best neighbour's pref (product in float32).
    compat = (prefs * prefs[best, np.arange(K)]).astype(np.float64)    # (N, K)

    # Sum dims in order (order matters for bit-exactness).
    move = np.zeros((len(pos), 2))
    for k in range(K):
        move = move + compat[:, k, None] * unit[:, k]

    return (pos + STEP_SIZE * move) % 1.0
