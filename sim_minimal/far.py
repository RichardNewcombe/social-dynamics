"""
Hearing beyond the crowd: an optional second pass of 'follow the leader'.

With only the 21 nearest to listen to, everyone in a group of more than that
hears nobody outside it, so groups cannot react to each other. Here each
particle also follows one leader per preference within a wider `reach`, more
faintly (`strength` times the usual step):

    move_i += strength * h * sum_k respond(voice_ik, voice_jk) * unit(i -> j)

with j the highest (or loudest) voice within reach. The voice is either

    own     the particle's own values, or
    crowd   the average of its own and its neighbours' values. A crowd that
            agrees is loud, a mixed one quiet, so this grows as groups form

Members of a group have the same neighbours or nearly so, get the same crowd
voice, choose the same leader and move together. Among equal voices the nearest
leads. Nobody is told what a
group is. Leaders within one spacing are ignored (already together), and from
any others closer than `apart` a particle moves away, so that groups do not
simply merge. Lengths are in particle spacings.
"""

import numpy as np
from numba import njit, prange

from . import fast, forces, solve
from .sim import N_NBR, STEP_SIZE

STRENGTH, REACH, APART = 0.1, 8.0, 3.0
TOGETHER = 1.0
DIGITS = 9           # voices that differ less than this are equal


@njit(parallel=True, cache=True)
def _crowd(q, prefs, start, order, g, n_nbr, limit):
    n, k_dims = prefs.shape
    out = np.empty((n, k_dims))
    for blk in prange((n + fast.BLOCK - 1) // fast.BLOCK):
        bd = np.empty(n_nbr)
        bi = np.empty(n_nbr, np.int64)
        total = np.empty(k_dims)
        for i in range(blk * fast.BLOCK, min(n, (blk + 1) * fast.BLOCK)):
            fast._knn(i, q, start, order, g, bd, bi)
            many = 1
            for k in range(k_dims):
                total[k] = prefs[i, k]
            for m in range(n_nbr):
                if bd[m] > limit * limit:
                    break
                many += 1
                for k in range(k_dims):
                    total[k] += prefs[bi[m], k]
            for k in range(k_dims):
                out[i, k] = total[k] / many
    return out


def voices(pos, prefs, crowd=True, n_nbr=N_NBR, within=solve.NO_LIMIT):
    """What each particle stands for when heard from afar, (N, K)."""
    if not crowd:
        return prefs.astype(np.float64)
    q, g, n_nbr, limit = solve.grid(pos, n_nbr, within)
    return _crowd(q, prefs, *fast._build_grid(q, g), g, n_nbr, limit)


@njit(parallel=True, cache=True)
def _pull(x, y, v, lead, weigh, near, apart):
    """Sum of the responses to the leaders, for sorted particles."""
    n = len(x)
    move = np.zeros((n, 2))
    for i in prange(n):
        for k in range(len(v)):
            j = lead[k, i]
            if j < 0:
                continue
            dx, dy = x[j] - x[i], y[j] - y[i]
            dx -= np.round(dx)
            dy -= np.round(dy)
            r = np.sqrt(dx * dx + dy * dy)
            if r <= near:
                continue
            w = solve._respond(v[k, i], v[k, j], weigh)
            if r < apart:
                w = -abs(w)
            move[i, 0] += w * dx / r
            move[i, 1] += w * dy / r
    return move


def move(pos, voice, loudest=False, weigh='both', strength=STRENGTH, reach=REACH,
         apart=APART, h=STEP_SIZE):
    """Displacement (N, 2) asked for by the far leaders, as a fraction of the
    square. loudest: the strongest voice of either sign leads, not the highest."""
    n = len(pos)
    d, g = 1 / np.sqrt(n), max(3, int(np.sqrt(n)))
    q = forces._wrapped(pos)
    start, order = fast._build_grid(q, g)
    x, y = forces._sorted(q, order)
    v = forces._sorted(voice, order)
    loud = np.round(np.abs(v) if loudest else v, DIGITS)
    lead = forces._leaders(x, y, loud, float(reach) * d, start, g)
    out = np.empty((n, 2))
    out[order] = strength * h * _pull(x, y, v, lead, solve.WEIGHS.index(weigh),
                                      TOGETHER * d, float(apart) * d)
    return out


def step(pos, prefs, crowd=True, strength=STRENGTH, reach=REACH, apart=APART,
         h=STEP_SIZE, **near):
    """One step of solve.step (options in near), plus the far leaders. They are
    the loudest under the rule 'loudest', and the highest under any other."""
    voice = voices(pos, prefs, crowd, near.get('n_nbr', N_NBR), near.get('within', solve.NO_LIMIT))
    far = move(pos, voice, near.get('rule') == 'loudest', near.get('weigh', 'both'),
               strength, reach, apart, h)
    return (solve.step(pos, prefs, h=h, **near) + far) % 1.0
