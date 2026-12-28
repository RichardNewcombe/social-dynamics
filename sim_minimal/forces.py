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

Electric and gravity can also `average` like the original rule: distances are
normalised away, so near and far count the same, and each particle moves by
the average direction, weighted by how well it matches each one:
    move = AVERAGE * pull * sum(match * direction) / sum(|match|)
Each divides by its own total, so the pulls are no longer equal both ways.

They can also follow leaders like the original rule, more or less strictly.
For each preference k, a particle turns the ones it sees down by
    exp((their value of k - the highest value of k it sees) / softness)
so softness 0 leaves one leader per preference and infinity leaves everyone.
Unlike the original's softmax, these are not made to add up to 1.

In every law particles take up space: after each move, any closer than `room`
are pushed apart. Pairs pull equally on each other, except in the far part of
'bonds', when averaging and when following leaders. Who is felt: everyone
within `reach`, or for 'bonds' everyone within `bond_reach` plus the `n_far`
nearest beyond it.
"""

import numpy as np
from numba import njit, prange

from .fast import _build_grid, _knn, BLOCK

LAWS = ('electric', 'gravity', 'magnet', 'bonds')
PULL = 0.004         # step per unit of force
ROOM = 0.35
REACH = 8.0          # at most 20, so that nobody is met twice round the edge
PASSES = 6           # rounds of separating overlapping particles, every step
BLOCKS, MANY = 48, 8000    # parts shared out to threads; particles that make it worth it
MOST_NEAR = 24       # places in the list of near ones (it is remade longer if needed)
MAX_MOVE = 0.08      # most a particle moves in one step
EVERYONE = np.inf    # softness: no leaders
HARD = 0.003         # any softness below this counts as 0
AVERAGE = 50         # with the default pull, 0.2 spacings if all pull one way
MAGNET = 0.03        # magnet strength, on the scale of the electric force
BOND_REACH, BOND_PULL, ALIKE, N_FAR = 0.6, 0.15, 0.6, 21   # law 'bonds'


def start_angles(n, seed=0):
    """Directions the magnets point in at the start."""
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, n)


@njit(fastmath=True, inline='always')
def _feel_values(x, y, v0, v1, v2, xi, yi, vi, room2, reach2):
    """Sum over particles x, y of match / (max(r, room)^2 r) * (dx, dy). No
    branches, so the processor handles several particles at a time."""
    ax = ay = 0.0
    p0, p1, p2 = vi
    for s in range(len(x)):
        dx, dy = x[s] - xi, y[s] - yi
        dx -= np.round(dx)
        dy -= np.round(dy)
        r2 = dx * dx + dy * dy
        f = (p0 * v0[s] + p1 * v1[s] + p2 * v2[s]) / (max(r2, room2) * np.sqrt(r2 + 1e-24))
        f = f if r2 <= reach2 else 0.0
        ax += f * dx
        ay += f * dy
    return ax, ay


@njit(fastmath=True, inline='always')
def _feel_directions(x, y, v0, v1, v2, xi, yi, vi, reach2):
    """Sum of match * unit vector, and of |match|: near and far count alike."""
    ax = ay = total = 0.0
    p0, p1, p2 = vi
    for s in range(len(x)):
        dx, dy = x[s] - xi, y[s] - yi
        dx -= np.round(dx)
        dy -= np.round(dy)
        r2 = dx * dx + dy * dy
        w = p0 * v0[s] + p1 * v1[s] + p2 * v2[s]
        w = w if 0 < r2 <= reach2 else 0.0
        f = w / np.sqrt(r2 + 1e-24)
        ax += f * dx
        ay += f * dy
        total += abs(w)
    return ax, ay, total


@njit(fastmath=True, inline='always')
def _feel_magnets(x, y, v0, v1, v2, xi, yi, vi, room2, reach2):
    """The same for magnets, values = (cos, sin, strength); also the torque."""
    ax = ay = turn = 0.0
    ci, si, wi = vi
    for s in range(len(x)):
        dx, dy = x[s] - xi, y[s] - yi
        dx -= np.round(dx)
        dy -= np.round(dy)
        r2 = dx * dx + dy * dy
        near2 = max(r2, room2)
        w = wi * v2[s] / near2
        w = w if 0 < r2 <= reach2 else 0.0
        back = 1 / np.sqrt(r2 + 1e-24)
        ux, uy, cj, sj = dx * back, dy * back, v0[s], v1[s]     # u towards j
        ai, aj = ci * ux + si * uy, cj * ux + sj * uy
        along = ci * cj + si * sj - 5 * ai * aj
        f = -3 * w / near2
        ax += f * (aj * ci + ai * cj + along * ux)
        ay += f * (aj * si + ai * sj + along * uy)
        fx, fy = 3 * aj * ux - cj, 3 * aj * uy - sj             # j's field here
        turn += w / np.sqrt(near2) * (ci * fy - si * fx)
    return ax, ay, turn


@njit(parallel=True, cache=True)
def _pairs(x, y, v0, v1, v2, u0, u1, u2, kind, room, reach, start, g, touch, most):
    """For particles sorted by grid cell: what everyone closer than reach asks
    of each, up to a constant: kind 0 the move; 1 (directions only) the move and
    the total weight; 2 (magnets) the move and the turn. Also a list of who is
    closer than touch (count per particle, ids). Lengths are fractions of the
    square. The values are u of the one who feels and v of the one felt."""
    n = len(x)
    move, turn = np.zeros((n, 2)), np.zeros(n)
    count, near = np.zeros(n, np.int64), np.empty((n, most), np.int32)
    w = 1 / g
    rings = min(int(np.ceil(reach * g)), (g - 1) // 2)
    close = min(int(np.ceil(touch * g)), (g - 1) // 2)
    for cy in prange(g):
        for cx in range(g):
            mine = range(start[cy * g + cx], start[cy * g + cx + 1])
            if len(mine) == 0:
                continue
            for oy in range(-rings, rings + 1):
                gap = max(0, abs(oy) - 1) * w
                if gap > reach:
                    continue
                wide = min(rings, int(np.sqrt(reach * reach - gap * gap) * g) + 1)
                row = ((cy + oy) % g) * g
                for side in (-g, 0, g):          # the row, cut where it wraps round
                    lo, hi = max(cx - wide - side, 0), min(cx + wide - side, g - 1)
                    if lo > hi:
                        continue
                    a, b = start[row + lo], start[row + hi + 1]
                    xs, ys, s0, s1, s2 = x[a:b], y[a:b], v0[a:b], v1[a:b], v2[a:b]
                    for i in mine:
                        vi = u0[i], u1[i], u2[i]
                        if kind == 2:
                            fx, fy, t = _feel_magnets(xs, ys, s0, s1, s2, x[i], y[i], vi,
                                                      room * room, reach * reach)
                            turn[i] += t
                        elif kind == 1:
                            fx, fy, t = _feel_directions(xs, ys, s0, s1, s2, x[i], y[i], vi,
                                                         reach * reach)
                            turn[i] += t
                        else:
                            fx, fy = _feel_values(xs, ys, s0, s1, s2, x[i], y[i], vi,
                                                  room * room, reach * reach)
                        move[i, 0] += fx
                        move[i, 1] += fy
            for i in mine:
                count[i] = _list_near(i, cx, cy, x, y, start, g, close, touch, near[i])
    return move, turn, count, near


@njit(parallel=True, cache=True)
def _leaders(x, y, p, reach, start, g):
    """For each preference k and particle i (sorted by grid cell), who within
    reach has the highest value (the nearest, if several do): ids (K, N), -1 if
    there is nobody."""
    lead, away = np.full(p.shape, -1), np.full(p.shape, np.inf)
    w = 1 / g
    rings = min(int(np.ceil(reach * g)), (g - 1) // 2)
    for cy in prange(g):
        for cx in range(g):
            for i in range(start[cy * g + cx], start[cy * g + cx + 1]):
                for oy in range(-rings, rings + 1):
                    gap = max(0, abs(oy) - 1) * w
                    if gap > reach:
                        continue
                    wide = min(rings, int(np.sqrt(reach * reach - gap * gap) * g) + 1)
                    for ox in range(-wide, wide + 1):
                        cell = ((cy + oy) % g) * g + (cx + ox) % g
                        for j in range(start[cell], start[cell + 1]):
                            for k in range(len(p)):
                                if j == i or (lead[k, i] >= 0 and p[k, j] < p[k, lead[k, i]]):
                                    continue
                                dx, dy = x[j] - x[i], y[j] - y[i]
                                dx -= np.round(dx)
                                dy -= np.round(dy)
                                r2 = dx * dx + dy * dy
                                if r2 <= reach * reach and (lead[k, i] < 0 or r2 < away[k, i]
                                                            or p[k, j] > p[k, lead[k, i]]):
                                    lead[k, i], away[k, i] = j, r2
    return lead


@njit(cache=True)
def _follow(x, y, p, lead, room, average):
    """What _pairs gives (kinds 0 and 1) when only the leaders are heard."""
    n = len(x)
    move, total = np.zeros((n, 2)), np.zeros(n)
    for i in range(n):
        for k in range(len(p)):
            j, w, first = lead[k, i], 0.0, True
            if j < 0:
                continue
            for m in range(len(p)):              # one particle can lead in several
                if lead[m, i] == j:
                    first &= m >= k
                    w += p[m, i] * p[m, j]
            if not first:
                continue
            dx, dy = x[j] - x[i], y[j] - y[i]
            dx -= np.round(dx)
            dy -= np.round(dy)
            r2 = dx * dx + dy * dy
            f = w / np.sqrt(r2 + 1e-24) / (1.0 if average else max(r2, room * room))
            move[i, 0] += f * dx
            move[i, 1] += f * dy
            total[i] += abs(w)
    return move, total


@njit(inline='always')
def _list_near(i, cx, cy, x, y, start, g, close, touch, near):
    """Fill near with the particles closer than touch to i; returns how many."""
    c = 0
    for oy in range(-close, close + 1):
        for ox in range(-close, close + 1):
            cell = ((cy + oy) % g) * g + (cx + ox) % g
            for j in range(start[cell], start[cell + 1]):
                dx, dy = x[j] - x[i], y[j] - y[i]
                dx -= np.round(dx)
                dy -= np.round(dy)
                if j != i and dx * dx + dy * dy < touch * touch:
                    if c < len(near):
                        near[c] = j
                    c += 1
    return c


@njit(parallel=True, cache=True)
def _lists(x, y, start, g, touch, most):
    n = len(x)
    count, near = np.zeros(n, np.int64), np.zeros((n, most), np.int32)
    close = min(int(np.ceil(touch * g)), (g - 1) // 2)
    for cy in prange(g):
        for cx in range(g):
            for i in range(start[cy * g + cx], start[cy * g + cx + 1]):
                count[i] = _list_near(i, cx, cy, x, y, start, g, close, touch, near[i])
    return count, near


@njit(inline='always')
def _shift(i, x, y, count, near, room):
    """How far i is pushed by the particles overlapping it (half each, a little
    less as one particle can overlap several)."""
    ax = ay = 0.0
    for s in range(count[i]):
        j = near[i, s]
        dx, dy = x[j] - x[i], y[j] - y[i]
        dx -= np.round(dx)
        dy -= np.round(dy)
        r2 = dx * dx + dy * dy
        if r2 < room * room:
            r = np.sqrt(r2)
            if r < 1e-9:                         # same spot: part them along x
                ax -= 0.3 * room * (1.0 if i < j else -1.0)
            else:
                f = 0.3 * (room - r) / r
                ax -= f * dx
                ay -= f * dy
    return ax, ay


@njit(inline='always')
def _round(b, x, y, nx, ny, sx, sy, count, near, room):
    """One round for block b. Returns the farthest anyone in it already is from
    where the list was made (sx, sy), squared."""
    n, far = len(x), 0.0
    for i in range(b * n // BLOCKS, (b + 1) * n // BLOCKS):
        gx, gy = x[i] - sx[i], y[i] - sy[i]
        far = max(far, gx * gx + gy * gy)
        ax, ay = _shift(i, x, y, count, near, room)
        nx[i], ny[i] = x[i] + ax, y[i] + ay
    return far


# Both do rounds in place until PASSES are done, or until someone is farther
# than spare from where the list was made, and return how many are done.
# Starting threads costs more than a small round, hence the plain one.
@njit(cache=True)
def _rounds_plain(x, y, sx, sy, count, near, room, spare, done):
    nx, ny = np.empty_like(x), np.empty_like(y)
    while done < PASSES:
        far = 0.0
        for b in range(BLOCKS):
            far = max(far, _round(b, x, y, nx, ny, sx, sy, count, near, room))
        if far > spare * spare:
            break
        x[:], y[:] = nx, ny
        done += 1
    return done


@njit(parallel=True, cache=True)
def _rounds_threaded(x, y, sx, sy, count, near, room, spare, done):
    nx, ny, far = np.empty_like(x), np.empty_like(y), np.empty(BLOCKS)
    while done < PASSES:
        for b in prange(BLOCKS):
            far[b] = _round(b, x, y, nx, ny, sx, sy, count, near, room)
        if far.max() > spare * spare:
            break
        for b in range(len(x)):
            x[b], y[b] = nx[b], ny[b]
        done += 1
    return done


def _list_size(room, max_move):
    """How far the list of near ones reaches (in spacings), so that it stays
    good while they move, and its number of places."""
    spare = 0.35 + min(2.5 * max(max_move - MAX_MOVE, 0), 0.5)
    return room + spare, int(MOST_NEAR * ((room + spare) / (room + 0.35)) ** 2)


def _push_apart(x, y, room, max_move=MAX_MOVE, listed=None):
    """Push overlapping particles apart, in place: PASSES rounds. Room and
    max_move in spacings. listed: a list of near ones made earlier, as
    (x, y, count, near, touch)."""
    n, done, d = len(x), 0, 1 / np.sqrt(len(x))
    reach, most = _list_size(room, max_move)
    room, reach = room * d, reach * d
    rounds = _rounds_threaded if n > MANY else _rounds_plain
    while True:
        if listed is not None:
            sx, sy, count, near, touch = listed
            if count.max(initial=0) <= near.shape[1]:
                done = rounds(x, y, sx, sy, count, near, room, (touch - room) / 2, done)
        if done == PASSES:
            return
        # (Re)make the list where they are now, with room for the fullest spot
        q = np.stack([x, y], 1) % 1.0
        q[q >= 1.0] = 0.0
        touch = reach
        g = min(max(3, int(1 / touch)), max(3, int(np.sqrt(n))))
        start, order = _build_grid(q, g)
        sq = _sorted(q, order)
        while True:
            count, ids = _lists(sq[0], sq[1], start, g, touch, most)
            if count.max(initial=0) <= most:
                break
            most = int(count.max())
        near = np.empty_like(ids)                # back from grid order to ours
        near[order] = order[ids]
        back = np.empty_like(count)
        back[order] = count
        listed = x.copy(), y.copy(), back, near, touch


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


def separate(pos, room):
    """Push every overlapping pair apart: PASSES rounds. Room in spacings."""
    x, y = pos.T.copy()
    _push_apart(x, y, room)
    return np.stack([x, y], 1) % 1.0


def _wrapped(pos):
    q = pos % 1.0
    q[q >= 1.0] = 0.0
    return q


@njit(cache=True)
def _sorted(values, order):
    """values[order] (N, K) as float64 columns (K, N)."""
    out = np.empty((values.shape[1], len(order)))
    for s in range(len(order)):
        for k in range(len(out)):
            out[k, s] = values[order[s], k]
    return out


@njit(cache=True)
def _advance(x, y, move, kick, order, d, max_move):
    """Move everyone in place: capped moves plus the kicks (which are in the
    original order, and may be empty)."""
    for s in range(len(x)):
        size = np.sqrt(move[s, 0] ** 2 + move[s, 1] ** 2)
        f = d * min(1.0, max_move / max(size, 1e-12))
        x[s] += move[s, 0] * f
        y[s] += move[s, 1] * f
        if len(kick):
            x[s] += kick[order[s], 0] * d
            y[s] += kick[order[s], 1] * d


@njit(cache=True)
def _unsorted(x, y, turn, order, angle):
    """Back to the original order: positions (N, 2) and new directions."""
    pos, new = np.empty((len(x), 2)), np.empty(len(x))
    for s in range(len(x)):
        i = order[s]
        pos[i, 0], pos[i, 1] = x[s] % 1.0, y[s] % 1.0
        new[i] = angle[i] + min(max(turn[s], -0.3), 0.3)
    return pos, new


def _felt(q, prefs, angle, law, pull, room, reach, max_move=MAX_MOVE,
          average=False, softness=EVERYONE):
    """Moves (in spacings) and turns under the electric, gravity or magnet law,
    for particles sorted by grid cell. Returns the order, positions, moves,
    turns and the list of near ones for _push_apart."""
    n = len(q)
    d = 1 / np.sqrt(n)
    g = max(3, int(np.sqrt(n)))                  # cells one spacing wide
    start, order = _build_grid(q, g)
    x, y = _sorted(q, order)
    p = _sorted(prefs, order)
    touch, most = _list_size(room, max_move)
    args = max(room, 0.1) * d, reach * d, start, g, touch * d, most    # no blow-up when touching
    if law == 'magnet':
        a = angle[order]
        v = np.cos(a), np.sin(a), 0.5 + 0.5 * np.abs(p[0])
        move, turn, count, ids = _pairs(x, y, *v, *v, 2, *args)
        w = pull * MAGNET
        move, turn = move * (w * d ** 4), turn * (20 * w * d ** 3)
    elif average or softness < EVERYONE:
        if len(p) > 3:
            raise ValueError('averaging and leaders take at most 3 preferences')
        lead = _leaders(x, y, p, reach * d, start, g) if softness < EVERYONE else None
        if softness < HARD:
            move, total = _follow(x, y, p, lead, args[0], average)
            count, ids = _lists(x, y, start, g, touch * d, most)
        else:
            u = v = p
            if softness < EVERYONE:              # turn each down, relative to the leader
                loud = np.exp((p - 1) / softness)
                u, v = p / np.take_along_axis(loud, np.maximum(lead, 0), 1), p * loud
            u, v = ([a[k] if k < len(p) else np.zeros(n) for k in range(3)] for a in (u, v))
            move, total, count, ids = _pairs(x, y, *v, *u, 1 if average else 0, *args)
        sign = pull if law == 'gravity' else -pull
        scale = AVERAGE / np.maximum(total, 1e-12)[:, None] if average else d ** 2
        move, turn = move * sign * scale, np.zeros(n)
    else:
        move = 0.0
        for k in range(0, len(p), 3):            # three preferences at a time
            v = [p[k + m] if k + m < len(p) else np.zeros(n) for m in range(3)]
            part, turn, count, ids = _pairs(x, y, *v, *v, 0, *args)
            move = move + part * ((pull if law == 'gravity' else -pull) * d ** 2)
    return order, x, y, move, turn, (x, y, count, ids, touch * d)


def moves(pos, prefs, angle, law, pull=PULL, room=ROOM, reach=REACH,
          bond_reach=BOND_REACH, n_far=N_FAR, average=False, softness=EVERYONE):
    """What the law asks of each particle: (move in spacings, turn). average
    and softness are for electric and gravity only."""
    n, q = len(pos), _wrapped(pos)
    if law == 'bonds':
        g = max(1, int(np.sqrt(n / 5)))
        return _bonds(q, prefs.astype(np.float64), pull, room, bond_reach, n_far, 1 / np.sqrt(n),
                      *_build_grid(q, g), g), np.zeros(n)
    order, _, _, sorted_move, sorted_turn, _ = _felt(q, prefs, angle, law, pull, room, float(reach),
                                                     average=average, softness=softness)
    move, turn = np.empty((n, 2)), np.empty(n)
    move[order], turn[order] = sorted_move, sorted_turn
    return move, turn


def step(pos, prefs, angle, law, pull=PULL, room=ROOM, jiggle=0.0, rng=None,
         max_move=MAX_MOVE, **who):
    """Advance one step. Returns (new positions, new magnet directions).
    jiggle: size of the random kick each step, in spacings (needs rng).
    max_move: moves longer than this are cut to it, in spacings.
    who: reach, average and softness, or bond_reach and n_far (see moves)."""
    n = len(pos)
    d = 1 / np.sqrt(n)
    kick = rng.normal(0, jiggle, (n, 2)) if jiggle > 0 else np.empty((0, 2))
    if law == 'bonds':
        move, turn = moves(pos, prefs, angle, law, pull, room, **who)
        x, y = pos.T.copy()
        order, listed = np.arange(n), None
    else:
        reach = float(who.get('reach', REACH))
        order, x, y, move, turn, listed = _felt(_wrapped(pos), prefs, angle, law, pull, room, reach,
                                                 max_move, who.get('average', False),
                                                 who.get('softness', EVERYONE))
        listed = (x.copy(), y.copy(), *listed[2:])
    _advance(x, y, move, kick, order, d, max_move)
    _push_apart(x, y, room, max_move, listed)
    return _unsorted(x, y, turn, order, angle)
