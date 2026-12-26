"""
Fast step for sim_minimal: one Numba pass doing the neighbour search (on a
uniform cell grid) and the movement together. Bit-identical to sim.step.

No fastmath: every float operation is done in the same order and precision
as sim.step, so results match to the last bit.
"""

import numpy as np
from numba import njit, prange

from .sim import N, K, N_NBR, STEP_SIZE

# Grid with ~N_NBR/4 particles per cell, so the 21 nearest usually sit
# within 2 rings of cells.
G = max(1, int(np.sqrt(N / (N_NBR / 4))))


def cells(n):
    """Grid cells per side for n particles: finer when there are more than N."""
    return G if n <= N else int(np.sqrt(n / (N_NBR / 4)))


BLOCK = 16                           # particles per parallel task


@njit(cache=True)
def _build_grid(q, g):
    """Sort particles by cell. Returns cell start offsets (g*g+1) and order."""
    n = q.shape[0]
    cell = np.empty(n, np.int64)
    start = np.zeros(g * g + 1, np.int64)
    for i in range(n):
        c = int(q[i, 1] * g) * g + int(q[i, 0] * g)
        cell[i] = c
        start[c + 1] += 1
    for c in range(g * g):
        start[c + 1] += start[c]
    fill = start[:-1].copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        order[fill[cell[i]]] = i
        fill[cell[i]] += 1
    return start, order


@njit(inline='always')
def _knn(i, q, start, order, g, bd, bi):
    """Fill bd/bi with i's nearest neighbours, sorted by squared distance
    (ties: first found), measured the same way cKDTree does on the torus."""
    n_nbr = bd.shape[0]
    bd[:] = np.inf
    bi[:] = -1
    w = 1.0 / g                      # cell width
    max_r = (g - 1) // 2             # rings beyond this would revisit cells
    px, py = q[i, 0], q[i, 1]
    cx, cy = int(px * g), int(py * g)
    r = 0
    while True:
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                if abs(ox) != r and abs(oy) != r:
                    continue             # only the new ring
                c = ((cy + oy) % g) * g + (cx + ox) % g
                for s in range(start[c], start[c + 1]):
                    j = order[s]
                    if j == i:
                        continue
                    dx = q[j, 0] - px
                    dy = q[j, 1] - py
                    if dx > 0.5:
                        dx -= 1.0
                    elif dx < -0.5:
                        dx += 1.0
                    if dy > 0.5:
                        dy -= 1.0
                    elif dy < -0.5:
                        dy += 1.0
                    d2 = dx * dx + dy * dy
                    if d2 < bd[n_nbr - 1]:
                        m = n_nbr - 1
                        while m > 0 and bd[m - 1] > d2:
                            bd[m] = bd[m - 1]
                            bi[m] = bi[m - 1]
                            m -= 1
                        bd[m] = d2
                        bi[m] = j
        # Everything within r cell-widths has now been seen.
        if bd[n_nbr - 1] < (r * w) * (r * w) or r >= max_r:
            return
        r += 1


@njit(inline='always')
def _move(i, pos, prefs, bi, k_dims, step_size, new_pos):
    """Move i toward the best neighbour in each dim (same maths as sim.step)."""
    mx = 0.0
    my = 0.0
    for kk in range(k_dims):
        b = bi[0]
        best = prefs[b, kk]
        for m in range(1, bi.shape[0]):      # argmax, first wins on ties
            v = prefs[bi[m], kk]
            if v > best:
                best = v
                b = bi[m]
        dx = pos[b, 0] - pos[i, 0]
        dy = pos[b, 1] - pos[i, 1]
        dx -= np.round(dx)
        dy -= np.round(dy)
        dist = np.sqrt(dx * dx + dy * dy)
        if dist < 1e-12:
            dist = 1e-12
        compat = np.float64(prefs[i, kk] * prefs[b, kk])   # float32 product
        mx = mx + compat * (dx / dist)
        my = my + compat * (dy / dist)
    new_pos[i, 0] = (pos[i, 0] + step_size * mx) % 1.0
    new_pos[i, 1] = (pos[i, 1] + step_size * my) % 1.0


@njit(parallel=True, cache=True)
def _step(pos, q, prefs, start, order, g, n_nbr, k_dims, step_size):
    n = pos.shape[0]
    new_pos = np.empty_like(pos)
    for blk in prange((n + BLOCK - 1) // BLOCK):
        bd = np.empty(n_nbr)                 # scratch, reused across the block
        bi = np.empty(n_nbr, np.int64)
        for i in range(blk * BLOCK, min(n, (blk + 1) * BLOCK)):
            _knn(i, q, start, order, g, bd, bi)
            _move(i, pos, prefs, bi, k_dims, step_size, new_pos)
    return new_pos


def step(pos, prefs, h=STEP_SIZE):
    """Same as sim.step(pos, prefs), much faster. h: step size, as a fraction
    of the square."""
    q = pos % 1.0
    g = cells(len(pos))
    start, order = _build_grid(q, g)
    return _step(pos, q, prefs, start, order, g, N_NBR, K, h)
