"""
Optional variants of the sim_minimal step. Independent switches:

  rule    'highest'    leader in each dim = neighbour with the highest value
                       (the original rule; repulsive when the signs differ)
          'loudest'    leader = neighbour with the strongest value, + or -, so
                       strongly negative ones are heard too
          'bestworst'  in each dim, move toward the best match and away from
                       the worst match (largest / smallest own * other product)
          'softmax'    a smooth 'highest': in each dim every neighbour leads by
                       its share exp(value / tau) / sum over the neighbours.
                       tau -> 0 gives 'highest' back; larger tau blends more
  weigh   'both'       respond by own * leader's value (original)
          'own'        by own value * leader's sign: how much I care
          'leader'     by own sign * leader's value: how loud they are
          'signs'      by the signs alone, everyone at full strength
                       Toward or away is the same in all four
  mutual  False        only the follower moves (original)
          True         the leader is pulled back equally, so net momentum is 0
                       and pulls inside a cluster cancel
  solve   False        everyone reacts to current positions (original)
          True         everyone anticipates where the leaders they are drawn
                       to will be, by solving one sparse linear system

Who counts as a neighbour can also be changed: the n_nbr nearest, and of those
only the ones `within` that many particle spacings (1 / sqrt(N)).

With everything at its default, step() is fast.step(), bit for bit.

Energy: H = sum over links of w * distance, w = the response (see weigh).
With links held fixed, mutual + solve never raises H (up to the small distance
floor). The solve treats attraction (w > 0, convex) implicitly and repulsion
(w < 0, no minimum) as a fixed push from current positions; putting repulsion
in the matrix would make the system indefinite.
"""

import numpy as np
from numba import njit, prange
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from . import fast
from .sim import K, N_NBR, STEP_SIZE

RULES = ('highest', 'loudest', 'bestworst', 'softmax')
WEIGHS = ('both', 'own', 'leader', 'signs')
TAU = 0.3          # default softmax temperature, in units of preference value
N_REFINE = 2       # passes refreshing the link distances inside one solve
NO_LIMIT = 20.0    # `within` at or above this means any distance
MIN_DIST = 1e-5    # floor on link distance inside the solve


@njit(inline='always')
def _respond(own, other, weigh):
    """Response to a leader; weigh is a place in WEIGHS."""
    if weigh == 1:
        return own * np.sign(other)
    if weigh == 2:
        return np.sign(own) * other
    if weigh == 3:
        return np.sign(own) * np.sign(other)
    return own * other


@njit(parallel=True, cache=True)
def _links(q, prefs, start, order, g, n_nbr, limit, rule, weigh):
    """Leaders (N, L) and link weights (N, L); L = K, or 2K for 'bestworst'.
    rule and weigh are places in RULES and WEIGHS.
    A particle with nobody within `limit` leads itself, with weight 0."""
    n, k_dims = prefs.shape
    loudest, bestworst = rule == 1, rule == 2
    n_links = 2 * k_dims if bestworst else k_dims
    lead = np.empty((n, n_links), np.int64)
    w = np.zeros((n, n_links))
    for blk in prange((n + fast.BLOCK - 1) // fast.BLOCK):
        bd = np.empty(n_nbr)
        bi = np.empty(n_nbr, np.int64)
        for i in range(blk * fast.BLOCK, min(n, (blk + 1) * fast.BLOCK)):
            fast._knn(i, q, start, order, g, bd, bi)
            seen = 0
            while seen < n_nbr and bd[seen] <= limit * limit:
                seen += 1
            if seen == 0:
                lead[i] = i
                continue
            for k in range(k_dims):
                if bestworst:
                    own = np.float64(prefs[i, k])
                    hi = lo = own * np.float64(prefs[bi[0], k])
                    jhi = jlo = bi[0]
                    for m in range(1, seen):
                        v = own * np.float64(prefs[bi[m], k])
                        if v > hi:
                            hi, jhi = v, bi[m]
                        if v < lo:
                            lo, jlo = v, bi[m]
                    lead[i, k], lead[i, k_dims + k] = jhi, jlo
                    w[i, k] = _respond(own, np.float64(prefs[jhi, k]), weigh)
                    w[i, k_dims + k] = _respond(own, np.float64(prefs[jlo, k]), weigh)
                else:
                    b = bi[0]
                    for m in range(1, seen):
                        if (abs(prefs[bi[m], k]) > abs(prefs[b, k]) if loudest
                                else prefs[bi[m], k] > prefs[b, k]):
                            b = bi[m]
                    lead[i, k] = b
                    w[i, k] = np.float64(_respond(prefs[i, k], prefs[b, k], weigh))
    return lead, w


@njit(parallel=True, cache=True)
def _links_softmax(q, prefs, start, order, g, n_nbr, limit, tau, weigh):
    """Every neighbour is a leader: ids (N, n_nbr) and weights (N, n_nbr).

        w_ij = sum_k  share_ijk * response(prefs[i, k], prefs[j, k])

    The dims are summed because they all pull along the same line i -> j.
    """
    n, k_dims = prefs.shape
    lead = np.empty((n, n_nbr), np.int64)
    w = np.zeros((n, n_nbr))
    for blk in prange((n + fast.BLOCK - 1) // fast.BLOCK):
        bd = np.empty(n_nbr)
        bi = np.empty(n_nbr, np.int64)
        share = np.empty(n_nbr)
        for i in range(blk * fast.BLOCK, min(n, (blk + 1) * fast.BLOCK)):
            fast._knn(i, q, start, order, g, bd, bi)
            seen = 0
            while seen < n_nbr and bd[seen] <= limit * limit:
                seen += 1
            for m in range(n_nbr):          # places left over: itself, weight 0
                lead[i, m] = bi[m] if m < seen else i
            if seen == 0:
                continue
            for k in range(k_dims):
                top = np.float64(prefs[bi[0], k])
                for m in range(1, seen):
                    top = max(top, np.float64(prefs[bi[m], k]))
                total = 0.0
                for m in range(seen):       # relative to the top: no overflow
                    share[m] = np.exp((np.float64(prefs[bi[m], k]) - top) / tau)
                    total += share[m]
                own = np.float64(prefs[i, k])
                for m in range(seen):
                    w[i, m] += share[m] / total * _respond(own, np.float64(prefs[bi[m], k]), weigh)
    return lead, w


def grid(pos, n_nbr=N_NBR, within=NO_LIMIT):
    """Wrapped positions, grid cells per side, neighbour count and distance
    limit (as a fraction of the square) for fast._knn."""
    q = pos % 1.0
    q[q >= 1.0] = 0.0
    n = len(q)
    n_nbr = min(int(n_nbr), n - 1)
    g = fast.cells(n)
    if n_nbr != N_NBR:               # as many per cell as usual, and odd,
        g = max(3, int(np.sqrt(n / (n_nbr / 4)))) // 2 * 2 - 1   # to reach all round
        g = min(max(g, 3), 101)
    return q, g, n_nbr, within / np.sqrt(n) if within < NO_LIMIT else np.inf


def links(pos, prefs, rule='highest', tau=TAU, n_nbr=N_NBR, within=NO_LIMIT,
          weigh='both'):
    """Who each particle responds to, and how strongly (+ toward, - away).
    tau is only used by the 'softmax' rule."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if weigh not in WEIGHS:
        raise ValueError(f"weigh must be one of {WEIGHS}, got {weigh!r}")
    weigh = WEIGHS.index(weigh)
    q, g, n_nbr, limit = grid(pos, n_nbr, within)
    start, order = fast._build_grid(q, g)
    if rule == 'softmax':
        if not tau > 0:
            raise ValueError(f"tau must be positive, got {tau!r}")
        return _links_softmax(q, prefs, start, order, g, n_nbr, limit, float(tau), weigh)
    return _links(q, prefs, start, order, g, n_nbr, limit, RULES.index(rule), weigh)


def offsets(pos, lead):
    """Shortest vectors (N, L, 2) to the leaders, and their lengths (N, L)."""
    v = pos[lead] - pos[:, None]
    v -= np.round(v)
    return v, np.sqrt((v ** 2).sum(-1))


def energy(pos, lead, w):
    """Mean over particles of sum(w * distance to leader)."""
    return (w * offsets(pos, lead)[1]).sum() / len(pos)


def _to_leaders(lead, f):
    """Sum the link vectors f (N, L, 2) onto the leaders they point at."""
    b, f = lead.ravel(), f.reshape(-1, 2)
    return np.stack([np.bincount(b, f[:, d], len(lead)) for d in (0, 1)], 1)


def move_direct(pos, lead, w, mutual, h=STEP_SIZE):
    """Displacement when everyone reacts to current positions."""
    v, d = offsets(pos, lead)
    f = h * w[..., None] * v / np.maximum(d, 1e-12)[..., None]
    return f.sum(1) - (_to_leaders(lead, f) if mutual else 0.0)


def move_solved(pos, lead, w, mutual, h=STEP_SIZE):
    """Displacement dx when attraction uses the leaders' NEW positions:

        dx_i = h * sum_attract a * (v + dx_leader - dx_i)  +  repulsion,
        a = w / distance

    (plus the equal and opposite terms on the leaders if mutual). One-sided
    this is everyone's best reply to everyone else; mutual, the matrix is
    symmetric positive definite and dx minimises H plus the cost of moving.
    """
    n, n_links = lead.shape
    v, d = offsets(pos, lead)
    d = np.maximum(d, MIN_DIST)
    push = h * np.minimum(w, 0)[..., None] * v / d[..., None]
    fixed = push.sum(1) - (_to_leaders(lead, push) if mutual else 0.0)
    pull = h * np.maximum(w, 0)
    diag, i, b = np.arange(n), np.repeat(np.arange(n), n_links), lead.ravel()
    for _ in range(N_REFINE):
        a = pull / d
        f = a[..., None] * v
        rhs, dg = fixed + f.sum(1), 1.0 + a.sum(1)
        rows, cols, vals = [diag, i], [diag, b], [-a.ravel()]
        if mutual:
            rhs = rhs - _to_leaders(lead, f)
            dg = dg + np.bincount(b, a.ravel(), n)
            rows.append(b)
            cols.append(i)
            vals.append(-a.ravel())
        m = csc_matrix((np.concatenate([dg] + vals),
                        (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        dx = splu(m, permc_spec='MMD_AT_PLUS_A').solve(rhs)
        d = np.maximum(np.sqrt(((v + dx[lead] - dx[:, None]) ** 2).sum(-1)), MIN_DIST)
    return dx


def step(pos, prefs, rule='highest', mutual=False, solve=False, tau=TAU,
         n_nbr=N_NBR, within=NO_LIMIT, h=STEP_SIZE, weigh='both'):
    """Advance one step; returns new positions."""
    if (rule == 'highest' and weigh == 'both' and not mutual and not solve
            and n_nbr == N_NBR and within >= NO_LIMIT):
        return fast.step(pos, prefs, h)
    lead, w = links(pos, prefs, rule, tau, n_nbr, within, weigh)
    move = move_solved if solve else move_direct
    return (pos + move(pos, lead, w, mutual, h)) % 1.0


def describe(rule='highest', mutual=False, solve=False, tau=TAU,
             n_nbr=N_NBR, within=NO_LIMIT, weigh='both'):
    name = {'highest': 'highest value', 'loudest': 'loudest', 'bestworst': 'best/worst match',
            'softmax': f'softmax tau {tau:.3g}'}[rule]
    how = {'both': (), 'own': ('by own strength',), 'leader': ("by leader's voice",),
           'signs': ('by signs alone',)}[weigh]
    return ', '.join((name, *how,
                      'mutual' if mutual else 'one-sided',
                      'solved' if solve else 'direct')
                     + ((f'{n_nbr} nearest',) if n_nbr != N_NBR else ())
                     + ((f'within {within:.3g}',) if within < NO_LIMIT else ()))
