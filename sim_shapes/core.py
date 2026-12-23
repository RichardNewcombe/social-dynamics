"""
Particles that build shapes from their preferences.

The simplest version (partners = 'pairs', see _pairs below): take two random
particles, move both until they are as far apart as their preferences differ,
repeat. Nothing else is needed to rebuild the shape.

The other versions link every particle to some partners each step, every link
wants a length, and one sparse linear solve moves everyone at once (mutual
pulls, each anticipating where the others are going).
Open space, no wrap-around.
Lengths are in units of the shape: the target spans [-1, 1].

Who are my partners?
  'nearest'  the n_nbr nearest particles in space, recomputed every step.
  'pairs'    random pairs, one after another, `n_pairs` per step. No solve,
             no neighbours, no memory.
  'similar'  the `keep` particles most like me that I have met so far. I meet
             the N_LOOK nearest in space, and any strangers.
  plus, except for 'pairs', `strangers` particles picked at random each step
  (0 = purely local).

What does a link want?
  'preference'  distance = |p_i - p_j|: how far I want to be from you is how
                different we are. (= |p_i|^2 + |p_j|^2 - 2 p_i.p_j, squared)
  'two'         one of two lengths, the same two for everyone: NEAR if
                p_i.p_j > 0, FAR if not. Preferences only decide which.
  'shared'      one length for everyone: partners with p_i.p_j > 0 are drawn
                to SPACING, with strength p_i.p_j; the others are pushed away.
                Preferences then say who belongs together, never how far.
"""

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

PARTNERS = ('nearest', 'similar', 'pairs')
LENGTHS = ('preference', 'two', 'shared')
N_KEEP, N_LOOK = 6, 8
NEAR, FAR = 0.7, 1.5   # the two lengths in 'two' mode
SPACING = 0.15     # the one length in 'shared' mode
PUSH = 0.05        # push per step in 'shared' mode, times |p_i.p_j|
START = 1.125      # half-width of the random starting box
STIFF = 1.0        # link stiffness times step size
CG_TOL, CG_MAX = 1e-5, 500


@njit(cache=True)
def _pairs(pos, prefs, pick, mode):
    """One pair at a time: move both, half the way each, to the right distance."""
    for i, j in pick:
        if i == j:
            continue
        gap = pos[j] - pos[i]
        d = max(np.sqrt((gap ** 2).sum()), 1e-9)
        if mode == 0:
            want = np.sqrt(((prefs[i] - prefs[j]) ** 2).sum())
        else:
            dot = (prefs[i] * prefs[j]).sum()
            if mode == 1:
                want = NEAR if dot > 0 else FAR
            else:                            # draw together, or push apart
                want = SPACING if dot > 0 else d - PUSH * dot
        move = 0.5 * (1.0 - want / d) * gap
        pos[i] += move
        pos[j] -= move


@njit(cache=True)
def _more_similar(best, seen, prefs):
    """Keep the most similar of my current partners and those just seen."""
    n, m = best.shape
    out = np.empty_like(best)
    for i in range(n):
        dist = np.full(m, np.inf)
        who = np.full(m, -1)
        for c in range(m + seen.shape[1]):
            j = best[i, c] if c < m else seen[i, c - m]
            if j < 0 or j == i or (who == j).any():
                continue
            d = 0.0
            for k in range(prefs.shape[1]):
                d += (prefs[i, k] - prefs[j, k]) ** 2
            if d < dist[-1]:
                a = m - 1
                while a > 0 and dist[a - 1] > d:
                    dist[a], who[a] = dist[a - 1], who[a - 1]
                    a -= 1
                dist[a], who[a] = d, j
        out[i] = who
    return out


@njit(cache=True, fastmath=True)
def _cg(ptr, col, val, diag, rhs, dx):
    """Conjugate gradients from the guess dx, preconditioned by the diagonal.
    One thread on purpose: the arrays are small, and handing them out to many
    cores takes longer than the work. Returns (dx, iterations or -1)."""
    n, dim = rhs.shape
    r, p, ap = np.empty((n, dim)), np.empty((n, dim)), np.empty((n, dim))
    size = 0.0
    for k in range(dim):
        for i in range(n):
            size += rhs[i, k] ** 2
    stop = CG_TOL ** 2 * max(size, 1e-300)
    rz = left = 0.0
    for i in range(n):
        for k in range(dim):
            t = diag[i] * dx[i, k]
            for e in range(ptr[i], ptr[i + 1]):
                t -= val[e] * dx[col[e], k]
            r[i, k] = rhs[i, k] - t
            p[i, k] = r[i, k] / diag[i]
            rz += r[i, k] * p[i, k]
            left += r[i, k] ** 2
    for it in range(CG_MAX):
        if left <= stop:
            return dx, it
        pap = 0.0
        if dim == 2:                        # the common case, one pass per row
            for i in range(n):
                a, b = diag[i] * p[i, 0], diag[i] * p[i, 1]
                for e in range(ptr[i], ptr[i + 1]):
                    a -= val[e] * p[col[e], 0]
                    b -= val[e] * p[col[e], 1]
                ap[i, 0], ap[i, 1] = a, b
                pap += a * p[i, 0] + b * p[i, 1]
        else:
            for i in range(n):
                for k in range(dim):
                    t = diag[i] * p[i, k]
                    for e in range(ptr[i], ptr[i + 1]):
                        t -= val[e] * p[col[e], k]
                    ap[i, k] = t
                    pap += t * p[i, k]
        alpha = rz / pap
        new = left = 0.0
        for i in range(n):
            for k in range(dim):
                dx[i, k] += alpha * p[i, k]
                r[i, k] -= alpha * ap[i, k]
                left += r[i, k] ** 2
                new += r[i, k] ** 2 / diag[i]
        for i in range(n):
            for k in range(dim):
                p[i, k] = r[i, k] / diag[i] + new / rz * p[i, k]
        rz = new
    return dx, -1


@njit(cache=True)
def _solve(pos, prefs, links, mode, guess):
    """Displacement dx from (I + STIFF * L) dx = forces, where L is the
    (symmetric, positive) matrix of the links' weights."""
    n, dim = pos.shape
    m = links.shape[1]
    w = np.zeros((n, m))
    rhs = np.zeros((n, dim))
    diag = np.ones(n)
    v = np.empty(dim)
    for i in range(n):
        for a in range(m):
            j = links[i, a]
            if j < 0 or j == i:
                continue
            d = 0.0
            for k in range(dim):
                v[k] = pos[j, k] - pos[i, k]
                d += v[k] ** 2
            d = max(np.sqrt(d), 1e-9)
            dot = gap = 0.0
            for k in range(prefs.shape[1]):
                dot += prefs[i, k] * prefs[j, k]
                gap += (prefs[i, k] - prefs[j, k]) ** 2
            if mode == 2 and dot <= 0:
                f = PUSH * dot / d           # apart, a fixed push
            else:
                want = np.sqrt(gap) if mode == 0 else SPACING if mode == 2 else NEAR if dot > 0 else FAR
                w[i, a] = STIFF * (dot if mode == 2 else 1.0)
                f = w[i, a] * (1.0 - want / d)
                diag[i] += w[i, a]
                diag[j] += w[i, a]
            for k in range(dim):
                rhs[i, k] += f * v[k]
                rhs[j, k] -= f * v[k]
    # both directions of every link, grouped by row, so rows can run in parallel
    ptr = np.zeros(n + 1, np.int64)
    for i in range(n):
        for a in range(m):
            if w[i, a] > 0:
                ptr[i + 1] += 1
                ptr[links[i, a] + 1] += 1
    ptr = np.cumsum(ptr)
    fill = ptr[:-1].copy()
    col = np.empty(ptr[-1], np.int64)
    val = np.empty(ptr[-1])
    for i in range(n):
        for a in range(m):
            if w[i, a] > 0:
                j = links[i, a]
                col[fill[i]], val[fill[i]] = j, w[i, a]
                col[fill[j]], val[fill[j]] = i, w[i, a]
                fill[i] += 1
                fill[j] += 1
    # i and j often pick each other: merge the two entries into one
    at = np.full(n, -1)
    out = 0
    first = ptr[0]
    for i in range(n):
        begin = out
        for e in range(first, ptr[i + 1]):
            j = col[e]
            if at[j] >= begin:
                val[at[j]] += val[e]
            else:
                at[j], col[out], val[out] = out, j, val[e]
                out += 1
        first = ptr[i + 1]
        ptr[i + 1] = out
    return _cg(ptr, col[:out], val[:out], diag, rhs, guess.copy())


class World:
    def __init__(self, prefs, dim=2, seed=0, partners='nearest', n_nbr=21,
                 strangers=0, length='preference', keep=N_KEEP, n_pairs=500):
        self.prefs = np.asarray(prefs, np.float64)
        self.partners, self.n_nbr = partners, n_nbr
        self.strangers, self.length = strangers, length
        self.keep, self.n_pairs = keep, n_pairs
        self.reset(dim, seed)

    def reset(self, dim=None, seed=None):
        self.dim = dim or self.dim
        self.seed = self.seed if seed is None else seed
        self.rng = np.random.default_rng(self.seed)
        n = len(self.prefs)
        self.pos = self.rng.uniform(-START, START, (n, self.dim))
        self.best = self.rng.integers(0, n, (n, self.keep))
        self.steps = 0
        self.last_move = np.zeros_like(self.pos)

    def nearest(self, k):
        """(N, k) nearest others. Self is removed by index, not position."""
        idx = cKDTree(self.pos).query(self.pos, k=k + 1, workers=-1)[1]
        me = idx == np.arange(len(idx))[:, None]
        me[~me.any(1), -1] = True      # self crowded out by exact duplicates
        return idx[~me].reshape(len(idx), k)

    def step(self):
        n = len(self.pos)
        mode = LENGTHS.index(self.length)
        if self.partners == 'pairs':
            before = self.pos.copy()
            _pairs(self.pos, self.prefs, self.rng.integers(0, n, (self.n_pairs, 2)), mode)
            self.last_move, self.iterations = self.pos - before, 0
            self.steps += 1
            return
        far = self.rng.integers(0, n, (n, self.strangers))
        if self.partners == 'similar':
            self._resize_memory()
            if self.keep:
                self.best = _more_similar(self.best, np.c_[self.nearest(N_LOOK), far],
                                          self.prefs)
            links = np.c_[self.best, far]
        else:
            links = np.c_[self.nearest(self.n_nbr), far]
        # the last move is a good first guess for this one
        dx, self.iterations = _solve(self.pos, self.prefs, links,
                                     mode, self.last_move)
        if self.iterations < 0 or not np.isfinite(dx).all():
            raise RuntimeError('the linear solve did not converge')
        self.pos, self.last_move = self.pos + dx, dx
        self.steps += 1

    def _resize_memory(self):
        """`keep` may change while running: forget the least similar partners,
        or leave empty places (-1) to fill."""
        n, had = self.best.shape
        if had != self.keep:
            empty = np.full((n, max(self.keep - had, 0)), -1)
            self.best = np.c_[self.best[:, :self.keep], empty]

    def scatter(self, share=1 / 3):
        """Throw a random share of the particles around and wipe their memory."""
        n = len(self.pos)
        hit = self.rng.random(n) < share
        mid = np.median(self.pos, 0)
        self.pos[hit] = mid + self.rng.uniform(-START, START, (hit.sum(), self.dim))
        self.best[hit] = self.rng.integers(0, n, (hit.sum(), self.best.shape[1]))

    def misfit(self, pairs=20000):
        """How far distances between random pairs are from the target
        (0 = the whole shape, about 0.6 = random)."""
        r = np.random.default_rng(0)
        i, j = r.integers(0, len(self.pos), (2, pairs))
        d = np.linalg.norm(self.pos[i] - self.pos[j], axis=1)
        t = np.linalg.norm(self.prefs[i] - self.prefs[j], axis=1)
        scale = (d @ t) / max(d @ d, 1e-300)
        return np.sqrt(((t - scale * d) ** 2).mean() / (t ** 2).mean())

    def copies(self, k=21, tol=0.15, min_size=20, tries=400):
        """Find separate copies of the shape. Particles lay the target over
        their k nearest neighbours as well as they can (turned or mirrored,
        never stretched). A good local fit predicts where every particle
        belongs in that copy; the copy owns those within `tol` of their
        place. Copies are taken greedily, most particles first.
        Returns (labels, sizes): label -1 = in no copy, 0 = biggest copy."""
        n, d = self.pos.shape
        labels, sizes = np.full(n, -1), []
        if self.prefs.shape[1] != d:
            return labels, np.array(sizes, int)
        nb = np.c_[np.arange(n), self.nearest(k)]
        x, p = self.pos[nb], self.prefs[nb]
        xm, pm = x.mean(1), p.mean(1)
        x, p = x - xm[:, None], p - pm[:, None]
        u, _, vt = np.linalg.svd(np.einsum('nka,nkb->nab', p, x))
        rot = u @ vt                                    # x ~ p @ rot
        err = np.sqrt(((p @ rot - x) ** 2).sum(-1).mean(1))
        good = np.nonzero(err < tol)[0]
        good = good[::max(1, -(-len(good) // tries))]
        if len(good) == 0:
            return labels, np.array(sizes, int)
        shift = xm[good] - np.einsum('na,nab->nb', pm[good], rot[good])
        place = np.einsum('na,gab->gnb', self.prefs, rot[good]) + shift[:, None]
        fits = ((place - self.pos) ** 2).sum(-1) < tol ** 2
        while True:
            count = fits.sum(1)
            g = count.argmax()
            if count[g] < min_size:
                return labels, np.array(sizes, int)
            mine = fits[g].copy()
            labels[mine] = len(sizes)
            sizes.append(int(count[g]))
            fits[:, mine] = False
