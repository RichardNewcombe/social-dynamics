"""
Other laws for the same particles: each still has fixed preference values, but
instead of following a leader it feels every particle around it, more strongly
the closer it is. Distances are in particle spacings (1 / sqrt(N)).

    electric   opposite values attract, similar values repel. A clump cancels
               itself out inside, so outsiders feel only what is left over.
    gravity    similar values attract, opposite values repel. Nothing cancels:
               the bigger the clump, the stronger it pulls.
    magnet     each particle is a small magnet that can turn (preference 0 sets
               its strength).
    bonds      strong short bonds between similar particles, and beyond them
               the original rule (follow the highest value), much weaker.

In every law particles take up space: after each move, any closer than `room`
are pushed apart. Pairs pull equally on each other, except in the far part of
'bonds'. Who is felt: everyone within `reach`, or for 'bonds' everyone within
`bond_reach` plus the `n_far` nearest beyond it.
"""

import numpy as np
from numba import njit, prange

from .fast import _build_grid, _knn, BLOCK

LAWS = ('electric', 'gravity', 'magnet', 'bonds')
PULL = 0.004         # step per unit of force
ROOM = 0.35
REACH = 8.0          # at most 20, so that nobody is met twice round the edge
PASSES = 6           # rounds of separating overlapping particles, every step
MAX_MOVE = 0.08      # most a particle moves in one step
MAGNET = 0.03        # magnet strength, on the scale of the electric force
BOND_REACH, BOND_PULL, ALIKE, N_FAR = 0.6, 0.15, 0.6, 21   # law 'bonds'


def start_angles(n, seed=0):
    """Directions the magnets point in at the start."""
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, n)


@njit(parallel=True, cache=True)
def _pairs(q, p, angle, law, pull, room, reach, d, start, order, g):
    """Moves (in spacings) and turns from all pairs closer than reach."""
    n, dims = p.shape
    move, turn = np.zeros((n, 2)), np.zeros(n)
    cos, sin = np.cos(angle), np.sin(angle)
    rings = min(int(np.ceil(reach * d * g)), (g - 1) // 2)
    for i in prange(n):
        ci, si = cos[i], sin[i]
        cx, cy = int(q[i, 0] * g), int(q[i, 1] * g)
        mx = my = torque = 0.0
        for oy in range(-rings, rings + 1):
            for ox in range(-rings, rings + 1):
                c = ((cy + oy) % g) * g + (cx + ox) % g
                for s in range(start[c], start[c + 1]):
                    j = order[s]
                    if j == i:
                        continue
                    dx, dy = q[j, 0] - q[i, 0], q[j, 1] - q[i, 1]
                    dx -= np.round(dx)
                    dy -= np.round(dy)
                    r = np.sqrt(dx * dx + dy * dy) / d
                    if r > reach:
                        continue
                    r = max(r, 1e-6)
                    ux, uy = dx / d / r, dy / d / r        # towards j
                    near = max(r, room, 0.1)               # no blow-up when touching
                    if law < 2:
                        same = 0.0
                        for k in range(dims):
                            same += p[i, k] * p[j, k]
                        f = pull * (same if law == 1 else -same) / near ** 2
                        mx += f * ux
                        my += f * uy
                    else:
                        cj, sj = cos[j], sin[j]
                        w = pull * MAGNET * (0.5 + 0.5 * abs(p[i, 0])) * (0.5 + 0.5 * abs(p[j, 0]))
                        ai, aj = ci * ux + si * uy, cj * ux + sj * uy
                        f = -3 * w / near ** 4
                        along = ci * cj + si * sj - 5 * ai * aj
                        mx += f * (aj * ci + ai * cj + along * ux)
                        my += f * (aj * si + ai * sj + along * uy)
                        fx, fy = 3 * aj * ux - cj, 3 * aj * uy - sj    # j's field here
                        torque += 20 * w / near ** 3 * (ci * fy - si * fx)
        move[i, 0], move[i, 1], turn[i] = mx, my, torque
    return move, turn


@njit(parallel=True, cache=True)
def _bonds(q, p, pull, room, bond_reach, n_far, d, start, order, g):
    n, dims = p.shape
    move = np.zeros((n, 2))
    far = 5 * pull                      # the default is 1/50 of a spacing
    n_near = min(max(34, int(6 * (bond_reach / max(room, 0.1)) ** 2) + 10), 200)
    n_nbr = min(n_near + n_far, n - 1)
    for blk in prange((n + BLOCK - 1) // BLOCK):
        bd, bi = np.empty(n_nbr), np.empty(n_nbr, np.int64)
        for i in range(blk * BLOCK, min(n, (blk + 1) * BLOCK)):
            _knn(i, q, start, order, g, bd, bi)
            m = 0
            while m < n_nbr and bi[m] >= 0 and np.sqrt(bd[m]) < bond_reach * d:
                j, r = bi[m], np.sqrt(bd[m]) / d
                dot = a = b = 0.0
                for k in range(dims):
                    dot += p[i, k] * p[j, k]
                    a += p[i, k] ** 2
                    b += p[j, k] ** 2
                f = 0.0
                if r > room and dot > ALIKE * np.sqrt(a * b):
                    f = BOND_PULL * (r - room) / max(r, 1e-6)
                dx, dy = q[j, 0] - q[i, 0], q[j, 1] - q[i, 1]
                move[i, 0] += f * (dx - np.round(dx)) / d
                move[i, 1] += f * (dy - np.round(dy)) / d
                m += 1
            end = min(n_nbr, m + n_far)
            if end == m:
                continue
            for k in range(dims):
                lead = bi[m]
                for t in range(m, end):
                    if bi[t] >= 0 and p[bi[t], k] > p[lead, k]:
                        lead = bi[t]
                dx, dy = q[lead, 0] - q[i, 0], q[lead, 1] - q[i, 1]
                dx -= np.round(dx)
                dy -= np.round(dy)
                f = far * p[i, k] * p[lead, k] / max(np.sqrt(dx * dx + dy * dy), 1e-12)
                move[i, 0] += f * dx
                move[i, 1] += f * dy
    return move


@njit(parallel=True, cache=True)
def _separate(q, room, start, order, g):
    """Push every overlapping pair apart, half each (a little less, as one
    particle can overlap several)."""
    n = q.shape[0]
    out = q.copy()
    rings = min(int(np.ceil(room * g)), (g - 1) // 2)
    for i in prange(n):
        cx, cy = int(q[i, 0] * g), int(q[i, 1] * g)
        for oy in range(-rings, rings + 1):
            for ox in range(-rings, rings + 1):
                c = ((cy + oy) % g) * g + (cx + ox) % g
                for s in range(start[c], start[c + 1]):
                    j = order[s]
                    dx, dy = q[j, 0] - q[i, 0], q[j, 1] - q[i, 1]
                    dx -= np.round(dx)
                    dy -= np.round(dy)
                    r = np.sqrt(dx * dx + dy * dy)
                    if j != i and r < room:
                        if r < 1e-9:            # same spot: part them along x
                            dx, dy, r = (1.0 if i < j else -1.0), 0.0, 1.0
                            f = 0.3 * room
                        else:
                            f = 0.3 * (room - r)
                        out[i, 0] -= f * dx / r
                        out[i, 1] -= f * dy / r
    return out


def separate(pos, room):
    g = max(3, int(np.sqrt(len(pos))))
    for _ in range(PASSES):
        q = pos % 1.0
        q[q >= 1.0] = 0.0
        pos = _separate(q, room / np.sqrt(len(pos)), *_build_grid(q, g), g)
    return pos % 1.0


def moves(pos, prefs, angle, law, pull=PULL, room=ROOM, reach=REACH,
          bond_reach=BOND_REACH, n_far=N_FAR):
    """What the law asks of each particle: (move in spacings, turn)."""
    n = len(pos)
    d = 1 / np.sqrt(n)
    q = pos % 1.0
    q[q >= 1.0] = 0.0
    p = prefs.astype(np.float64)
    if law == 'bonds':
        g = max(1, int(np.sqrt(n / 5)))
        return _bonds(q, p, pull, room, bond_reach, n_far, d, *_build_grid(q, g), g), np.zeros(n)
    g = max(3, int(np.sqrt(n) / 2))
    return _pairs(q, p, angle, LAWS.index(law), pull, room, float(reach), d, *_build_grid(q, g), g)


def step(pos, prefs, angle, law, pull=PULL, room=ROOM, jiggle=0.0, rng=None, **who):
    """Advance one step. Returns (new positions, new magnet directions).
    jiggle: size of the random kick each step, in spacings (needs rng).
    who: reach, or bond_reach and n_far (see moves)."""
    move, turn = moves(pos, prefs, angle, law, pull, room, **who)
    size = np.sqrt((move ** 2).sum(axis=1, keepdims=True))
    move *= np.minimum(1.0, MAX_MOVE / np.maximum(size, 1e-12))
    if jiggle > 0:
        move += rng.normal(0, jiggle, move.shape)
    return separate(pos + move / np.sqrt(len(pos)), room), angle + np.clip(turn, -0.3, 0.3)
