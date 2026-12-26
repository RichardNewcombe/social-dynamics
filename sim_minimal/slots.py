"""
Bonds that fill up. Each particle has a few bond slots, and a bond uses one up
on both of its particles, so "nobody else can have this partner". Distances are
in particle spacings (1 / sqrt(N)).

    strong bond   1 to 4 slots per particle, set by preference 0
    second bond   weaker; one slot on some of the particles, by preference 1
    weak pull     between everyone within `weak_reach`, never fills up

Every step: bonds stretched past REACH break; then free slots go to the closest
free pairs, a strong bond first if both have a slot for it. A bond is a spring
that pulls its two particles to `room`. As in forces.py, particles take up space.

A group held by strong bonds stops growing once its slots are used, and can
then only join others by the weaker ties: groups inside units inside clusters.
Unlike the other laws, this one remembers: who is bonded is part of its state.
"""

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .forces import MAX_MOVE, PASSES, ROOM

REACH = 0.6                      # bonds form and hold within this
SPRING = np.array([0.15, 0.05])  # strong, second
ONES, SECOND = 0.7, 0.4          # share with a single strong slot; with a second-bond slot
WEAK, WEAK_REACH = 0.0001, 2.5   # pull weak / r^3
JIGGLE = 0.02                    # this law needs some, or groups never meet
MOST = 12                        # slots when there is no limit: more than fit around one
SKIN = 0.7                       # pair list margin


def slot_counts(prefs, ones=ONES, second=SECOND, limit=True):
    """Slots of each kind on each particle, (2, N), from its fixed preferences."""
    if not limit:
        return np.stack([np.full(len(prefs), MOST), np.zeros(len(prefs), int)])
    a, b = (prefs[:, 0] + 1) / 2, (prefs[:, 1] + 1) / 2
    many = 2 + np.minimum(2, (3 * (a - ones) / max(1 - ones, 1e-9)).astype(int))
    return np.stack([np.where(a < ones, 1, many), (b < second).astype(int)])


@njit(cache=True)
def _gap(x, i, j, side):
    dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
    dx -= side * np.round(dx / side)
    dy -= side * np.round(dy / side)
    return dx, dy, np.sqrt(dx * dx + dy * dy)


@njit(cache=True)
def _drop(bond, used, kind, i, j):
    for a, b in ((i, j), (j, i)):
        for k in range(used[kind, a]):
            if bond[kind, a, k] == b:
                used[kind, a] -= 1
                bond[kind, a, k] = bond[kind, a, used[kind, a]]
                break


@njit(cache=True)
def _rebond(x, pairs, side, slots, bond, used):
    """Break stretched bonds and any beyond the slots, then fill free slots."""
    n = len(x)
    for kind in range(2):
        for i in range(n):
            for k in range(used[kind, i] - 1, -1, -1):
                j = bond[kind, i, k]
                if k >= slots[kind, i] or _gap(x, i, j, side)[2] > REACH:
                    _drop(bond, used, kind, i, j)
    found, dist = [(0, 0) for _ in range(0)], [0.0 for _ in range(0)]
    for q in range(len(pairs)):
        i, j = pairs[q]
        r = _gap(x, i, j, side)[2]
        if r < REACH and ((used[0, i] < slots[0, i] and used[0, j] < slots[0, j]) or
                          (used[1, i] < slots[1, i] and used[1, j] < slots[1, j])):
            found.append((i, j))
            dist.append(r)
    for q in np.argsort(np.array(dist)):
        i, j = found[q]
        has = 2                          # the kind of bond this pair has, 2 = none
        for kind in range(2):
            for k in range(used[kind, i]):
                if bond[kind, i, k] == j:
                    has = kind
        for kind in range(has):          # a second bond may turn into a strong one
            if used[kind, i] < slots[kind, i] and used[kind, j] < slots[kind, j]:
                if has < 2:
                    _drop(bond, used, has, i, j)
                bond[kind, i, used[kind, i]] = j
                bond[kind, j, used[kind, j]] = i
                used[kind, i] += 1
                used[kind, j] += 1
                break


@njit(cache=True)
def _moves(x, pairs, side, bond, used, weak, weak_reach, room, spring):
    move = np.zeros_like(x)
    if weak > 0:
        for q in range(len(pairs)):
            i, j = pairs[q]
            dx, dy, r = _gap(x, i, j, side)
            if r < weak_reach:
                f = weak / max(r, room, 0.1) ** 3 / max(r, 1e-9)
                move[i, 0] += f * dx
                move[i, 1] += f * dy
                move[j, 0] -= f * dx
                move[j, 1] -= f * dy
    for kind in range(2):
        for i in range(len(x)):
            for k in range(used[kind, i]):
                dx, dy, r = _gap(x, i, bond[kind, i, k], side)
                if r > room:
                    f = spring[kind] * (r - room) / r
                    move[i, 0] += f * dx
                    move[i, 1] += f * dy
    return move


@njit(cache=True)
def _separate(x, pairs, side, room):
    for _ in range(PASSES):
        move = np.zeros_like(x)
        for q in range(len(pairs)):
            i, j = pairs[q]
            dx, dy, r = _gap(x, i, j, side)
            if r < room:
                if r < 1e-9:             # same spot: part them along x
                    dx, r = 1e-9, 1e-9
                f = 0.3 * (room - r) / r
                move[i, 0] -= f * dx
                move[i, 1] -= f * dy
                move[j, 0] += f * dx
                move[j, 1] += f * dy
        x += move


class Slots:
    """The law's state: the slots, and who is bonded to whom."""

    def __init__(self, prefs):
        n = len(prefs)
        self.prefs, self.side = prefs, np.sqrt(n)
        self.slots = slot_counts(prefs)
        self.bond = np.zeros((2, n, MOST), np.int64)     # partners; the first `used` count
        self.used = np.zeros((2, n), np.int64)
        self.pairs, self.at, self.cut = None, None, 0.0

    def _near(self, x, weak_reach, room):
        """All pairs that could matter, kept until something has moved far enough."""
        cut = max(weak_reach, REACH, room)
        if self.at is not None and cut == self.cut:
            gap = x - self.at
            gap -= self.side * np.round(gap / self.side)
            if (gap ** 2).sum(1).max() < (SKIN / 2 - 0.05) ** 2:
                return self.pairs
        self.cut, self.at = cut, x.copy()
        self.pairs = cKDTree(x, boxsize=self.side).query_pairs(cut + SKIN, output_type='ndarray')
        return self.pairs

    def moves(self, pos, weak=WEAK, weak_reach=WEAK_REACH, room=ROOM):
        """Update the bonds, then what bonds and weak pull ask of each particle."""
        x = self._wrap(pos)
        pairs = self._near(x, weak_reach, room)
        _rebond(x, pairs, self.side, self.slots, self.bond, self.used)
        return x, pairs, _moves(x, pairs, self.side, self.bond, self.used, weak,
                                weak_reach, room, SPRING)

    def _wrap(self, pos):
        x = (pos % 1.0) * self.side
        x[x >= self.side] = 0.0
        return x

    def step(self, pos, weak=WEAK, weak_reach=WEAK_REACH, room=ROOM, jiggle=JIGGLE, rng=None):
        """Advance one step; returns the new positions."""
        x, pairs, move = self.moves(pos, weak, weak_reach, room)
        size = np.sqrt((move ** 2).sum(axis=1, keepdims=True))
        move *= np.minimum(1.0, MAX_MOVE / np.maximum(size, 1e-12))
        if jiggle > 0:
            move += rng.normal(0, jiggle, move.shape)
        x += move
        _separate(x, pairs, self.side, room)
        return (x / self.side) % 1.0

    def bonds(self, kind):
        """Bonded pairs (M, 2) of one kind: 0 strong, 1 second."""
        i, k = np.nonzero(np.arange(MOST) < self.used[kind][:, None])
        j = self.bond[kind][i, k]
        return np.stack([i, j], 1)[i < j]

    def levels(self, pos):
        """Labels of each particle's group (strong bonds), unit (either bond)
        and cluster (touching)."""
        strong, second = self.bonds(0), self.bonds(1)
        touch = cKDTree(self._wrap(pos), boxsize=self.side).query_pairs(0.5, output_type='ndarray')
        return [label(len(pos), e) for e in (strong, np.vstack([strong, second]), touch)]

    def look(self, pos, i, weak=WEAK, weak_reach=WEAK_REACH, room=ROOM):
        """What particle i sees and feels, as neighbours.look returns it (written
        out separately from the fast code, to check one against the other)."""
        off = pos - pos[i]
        off = (off - np.round(off)) * self.side
        dist = np.sqrt((off ** 2).sum(1))
        ids = np.argsort(dist, kind='stable')
        ids = ids[(ids != i) & (dist[ids] < max(weak_reach, REACH))]
        r = dist[ids]
        w = np.where(r < weak_reach, weak / np.maximum(r, max(room, 0.1)) ** 3, 0.0)
        for kind in range(2):
            mine = np.isin(ids, self.bond[kind, i, :self.used[kind, i]])
            w += SPRING[kind] * mine * np.maximum(r - room, 0)
        return dict(ids=ids, offsets=off[ids], circles=[REACH, weak_reach],
                    pulls=w[:, None] * off[ids] / np.maximum(r, 1e-12)[:, None])


def label(n, pairs):
    """Connected groups, each named after its lowest particle number."""
    g = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (n, n)), directed=False)[1]
    return np.unique(g, return_index=True)[1][g]


def typical(labels):
    """Size of the group that a typical particle is in."""
    return (np.bincount(labels) ** 2).sum() / len(labels)
