"""
Check the bond slots law in slots.py.

    python -m sim_minimal.verify_slots
"""

import sys
from multiprocessing import get_context

import numpy as np

from . import slots
from .slots import Slots, slot_counts, typical


def start(seed, n=600):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, 2)), rng.uniform(-1, 1, (n, 3)), rng


def sound(s):
    """No particle over its slots, every bond held by both ends, one per pair."""
    n = s.used.shape[1]
    held = np.zeros((2, n, n), int)
    for kind in range(2):
        for i in range(n):
            np.add.at(held[kind, i], s.bond[kind, i, :s.used[kind, i]], 1)
    return ((s.used <= s.slots).all() and (held == held.transpose(0, 2, 1)).all()
            and held.sum(0).max(initial=0) <= 1)


def grow(job):
    """Typical size of groups, units and clusters; how many touching pairs of
    each sort still touch later (positions only)."""
    limit, seed = job
    x, p, rng = start(seed)
    s = Slots(p)
    s.slots = slot_counts(p, limit=limit)
    for t in range(12000):
        if t == 8000:
            then, (g, u, c), side = x, s.levels(x), s.side
        x = s.step(x, weak=0.00005, rng=rng)
    gap = lambda y: np.linalg.norm((y[:, None] - y - np.round(y[:, None] - y)) * side, axis=2)
    i, j = np.nonzero(np.triu(gap(then) < 0.5, 1))
    stay = gap(x)[i, j] < 0.6
    same = g[i] == g[j]
    sizes = [typical(v) for v in s.levels(x)]
    return sizes, stay[same].mean(), stay[~same].mean() if (~same).any() else np.nan, sound(s)


def main():
    ok = True

    def check(name, good, note=''):
        nonlocal ok
        ok &= bool(good)
        print('OK  ' if good else 'FAIL', name, note, flush=True)

    x, p, rng = start(0)
    s = Slots(p)
    share = np.bincount(s.slots[0], minlength=5)[1:] / len(p)
    check('preference 0 gives 1 to 4 slots, preference 1 the second bond',
          abs(share[0] - 0.7) < 0.06 and (share[1:] > 0.05).all() and set(s.slots[1]) == {0, 1},
          f'(shares {np.round(share, 2)})')
    fine = True
    for t in range(1500):
        if t == 700:
            s.slots = slot_counts(p, ones=0.95, second=0.1)     # as when a slider moves
        x = s.step(x, rng=rng)
        fine = fine and (t % 50 or sound(s))
    check('never more bonds than slots, always shared by both, also after changing them', fine)
    s.slots = slot_counts(p)
    for _ in range(1500):
        x = s.step(x, rng=rng)
    move = s.moves(x)[2]
    seen = np.array([s.look(x, i)['pulls'].sum(0) for i in range(len(x))])
    check('moves equal the plain version that is drawn', np.abs(move - seen).max() < 1e-12,
          f'(max diff {np.abs(move - seen).max():.0e})')
    check('pulls are mutual', np.abs(move.sum(0)).max() < 1e-10)
    nearest = np.sort(np.linalg.norm((x[:, None] - x - np.round(x[:, None] - x)) * s.side, axis=2), 1)[:, 1]
    check('particles keep their room', np.median(nearest) > 0.85 * slots.ROOM,
          f'(median gap {np.median(nearest):.2f}, least {nearest.min():.2f})')

    with get_context('spawn').Pool(4) as pool:
        runs = pool.map(grow, [(True, 0), (True, 1), (False, 0), (False, 1)])
    for (limit, seed), (size, same, other, good) in zip([(1, 0), (1, 1), (0, 0), (0, 1)], runs):
        note = f'(sizes {size[0]:.1f}, {size[1]:.1f}, {size[2]:.1f}; stay in touch {same:.2f} in a group, {other:.2f} between)'
        if limit:
            check(f'start {seed}: groups inside units inside clusters', good and
                  size[0] * 1.3 < size[1] and size[1] * 1.3 < size[2] and same > other + 0.3, note)
        else:
            check(f'start {seed}: without a limit there is one level', good and
                  size[2] < 1.05 * size[0] and size[0] > 12, note)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
