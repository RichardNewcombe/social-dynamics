"""
The softmax rule of sim_minimal for any number of particles, on an open plane
(no wrap-around), plus its exact gradient back through a whole run.

    share_ijk = exp(P[j,k] / tau) / sum over i's n_nbr nearest neighbours
    move_i    = h * sum_k P[i,k] * sum_j share_ijk * P[j,k] * unit(i -> j)

The preferences P (N, K) are the only thing that is ever trained. Nobody is
told where to go, and there is no clock and no global position.
"""

import numpy as np
from numba import njit

MIN_DIST = 1e-12


@njit(cache=True, fastmath=True)
def _nearest(x, nbrs):
    n, k = nbrs.shape
    best = np.empty(k)
    for i in range(n):
        c = 0
        for j in range(n):
            if j == i:
                continue
            d = (x[j, 0] - x[i, 0]) ** 2 + (x[j, 1] - x[i, 1]) ** 2
            if c < k or d < best[c - 1]:
                q = c if c < k else k - 1
                if c < k:
                    c += 1
                while q > 0 and best[q - 1] > d:
                    best[q] = best[q - 1]
                    nbrs[i, q] = nbrs[i, q - 1]
                    q -= 1
                best[q] = d
                nbrs[i, q] = j


@njit(cache=True)
def _run(x, prefs, steps, h, tau, n_nbr, path, path_nbrs):
    n, k_dims = prefs.shape
    e = np.exp((prefs - prefs.max()) / tau)
    nbrs = np.empty((n, n_nbr), np.int64)
    x = x.copy()
    for t in range(steps):
        _nearest(x, nbrs)
        if len(path):
            path[t] = x
            path_nbrs[t] = nbrs
        v = np.zeros((n, 2))
        for i in range(n):
            for k in range(k_dims):
                total = fx = fy = 0.0
                for m in range(n_nbr):
                    total += e[nbrs[i, m], k]
                for m in range(n_nbr):
                    j = nbrs[i, m]
                    dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                    w = e[j, k] / total * prefs[j, k] / max(np.sqrt(dx * dx + dy * dy), MIN_DIST)
                    fx += w * dx
                    fy += w * dy
                v[i, 0] += prefs[i, k] * fx
                v[i, 1] += prefs[i, k] * fy
        x = x + h * v
    if len(path):
        path[steps] = x
    return x


def run(x, prefs, steps, h, tau, n_nbr):
    """Positions after `steps` steps."""
    return _run(x, prefs, steps, h, tau, n_nbr, np.empty((0, 1, 2)), np.empty((0, 1, 1), np.int64))


def run_recorded(x, prefs, steps, h, tau, n_nbr):
    """Positions at every step (steps + 1, N, 2) and the neighbours used."""
    path = np.empty((steps + 1,) + x.shape)
    nbrs = np.empty((steps, len(x), n_nbr), np.int64)
    _run(x, prefs, steps, h, tau, n_nbr, path, nbrs)
    return path, nbrs


@njit(cache=True)
def gradient(path, path_nbrs, prefs, dloss, h, tau, soft_dist, cap=5.0):
    """d loss / d prefs. dloss[t] = d loss / d positions at step t.
    soft_dist limits the pull of near-coincident pairs, and cap the size of
    the signal carried back, so a rare collision cannot blow up the result
    (soft_dist = 0, cap = inf gives the exact gradient)."""
    steps, n, n_nbr = path_nbrs.shape
    k_dims = prefs.shape[1]
    e = np.exp((prefs - prefs.max()) / tau)
    out = np.zeros_like(prefs)
    back = dloss[steps].copy()
    share, along, mean = np.empty((k_dims, n_nbr)), np.empty(n_nbr), np.empty(k_dims)
    for t in range(steps - 1, -1, -1):
        x = path[t]
        new = back.copy()
        for i in range(n):
            bx, by = back[i, 0], back[i, 1]
            for m in range(n_nbr):
                j = path_nbrs[t, i, m]
                dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                along[m] = (bx * dx + by * dy) / max(np.sqrt(dx * dx + dy * dy), MIN_DIST)
            for k in range(k_dims):
                total = 0.0
                mean[k] = 0.0
                for m in range(n_nbr):
                    share[k, m] = e[path_nbrs[t, i, m], k]
                    total += share[k, m]
                for m in range(n_nbr):
                    share[k, m] /= total
                    mean[k] += share[k, m] * prefs[path_nbrs[t, i, m], k] * along[m]
                out[i, k] += h * mean[k]
                for m in range(n_nbr):
                    j = path_nbrs[t, i, m]
                    out[j, k] += h * prefs[i, k] * share[k, m] * (
                        along[m] + (prefs[j, k] * along[m] - mean[k]) / tau)
            for m in range(n_nbr):
                j = path_nbrs[t, i, m]
                w = 0.0
                for k in range(k_dims):
                    w += prefs[i, k] * share[k, m] * prefs[j, k]
                dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                d = max(np.sqrt(dx * dx + dy * dy), MIN_DIST)
                dx, dy = dx / d, dy / d
                r = w * h / max(d, soft_dist)
                gx, gy = r * (bx - along[m] * dx), r * (by - along[m] * dy)
                new[j, 0] += gx
                new[j, 1] += gy
                new[i, 0] -= gx
                new[i, 1] -= gy
        size = np.sqrt((new ** 2).sum())
        if size > cap:
            new *= cap / size
        back = new + dloss[t]
    return out
