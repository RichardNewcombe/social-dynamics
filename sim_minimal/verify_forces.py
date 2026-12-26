"""
Check the laws in forces.py.

    python -m sim_minimal.verify_forces
"""

import sys
from multiprocessing import get_context

import numpy as np
from numba import set_num_threads
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import forces


def direct(pos, p, law, pull, room):
    """The electric and gravity moves again, written out plainly over all pairs."""
    d = 1 / np.sqrt(len(pos))
    r = pos[None] - pos[:, None]
    r = (r - np.round(r)) / d
    dist = np.linalg.norm(r, axis=2)
    np.fill_diagonal(dist, np.inf)
    f = pull * (p @ p.T) * (1 if law == 'gravity' else -1) / np.maximum(dist, room) ** 2
    f = np.where(dist <= forces.REACH, f, 0)
    return ((f / dist)[:, :, None] * r).sum(axis=1)


def plain_step(pos, p, angle, law, room, pull=forces.PULL, max_move=forces.MAX_MOVE):
    """One whole step written out plainly, given the moves the law asks for."""
    d = 1 / np.sqrt(len(pos))
    move, turn = forces.moves(pos, p, angle, law, pull, room)
    size = np.linalg.norm(move, axis=1, keepdims=True)
    pos = pos + move * np.minimum(1, max_move / np.maximum(size, 1e-12)) * d
    for _ in range(forces.PASSES):
        r = pos[None] - pos[:, None]
        r = (r - np.round(r)) / d
        dist = np.linalg.norm(r, axis=2)
        np.fill_diagonal(dist, np.inf)
        f = 0.3 * np.maximum(room - dist, 0) / dist
        pos = pos - (f[:, :, None] * r).sum(axis=1) * d
    return pos, angle + np.clip(turn, -0.3, 0.3)


def clumps(pos, link=0.5):
    """Label of the touching clump each particle is in."""
    n = len(pos)
    e = cKDTree(pos % 1.0, boxsize=1).query_pairs(link / np.sqrt(n), output_type='ndarray')
    return connected_components(coo_matrix((np.ones(len(e)), e.T), (n, n)), directed=False)[1]


def leftover(pos, p):
    """Median |sum of values| of clumps of 5 or more, over that of one particle."""
    c = clumps(pos)
    n = np.bincount(c)
    total = np.stack([np.bincount(c, v) for v in p.T], axis=1)[n >= 5]
    return np.median(np.linalg.norm(total, axis=1)) / np.linalg.norm(p, axis=1).mean(), n


def grow(law, seed=0, steps=2500, n=800):
    """Run one law from a random start (in its own process, see main)."""
    rng = np.random.default_rng(seed)
    x, p, a = rng.uniform(0, 1, (n, 2)), rng.uniform(-1, 1, (n, 3)), forces.start_angles(n)
    for _ in range(steps):
        x, a = forces.step(x, p, a, law)
    return law, x, p


def main():
    ok = True

    def check(name, good, note=''):
        nonlocal ok
        ok &= bool(good)
        print('OK  ' if good else 'FAIL', name, note, flush=True)

    rng = np.random.default_rng(0)
    pos, p = rng.uniform(0, 1, (800, 2)), rng.uniform(-1, 1, (800, 3))
    angle = forces.start_angles(800)
    for law in ('electric', 'gravity'):
        gap = np.abs(forces.moves(pos, p, angle, law)[0] - direct(pos, p, law, forces.PULL, forces.ROOM)).max()
        check(f'{law}: grid equals all pairs written out', gap < 1e-12, f'(max diff {gap:.0e})')
    for law in ('electric', 'gravity', 'magnet'):
        total = np.abs(forces.moves(pos, p, angle, law)[0].sum(axis=0)).max()
        check(f'{law}: pulls are mutual', total < 1e-9, f'(sum {total:.0e})')

    crush = pos.copy()
    crush[:300] = 0.5 + (crush[:300] - 0.5) * 0.05      # many more near ones than usual
    for law in forces.LAWS:
        worst = 0.0
        for x in (pos, crush):
            for room in (0.2, forces.ROOM, 0.8):
                (a, b), (c, e) = forces.step(x, p, angle, law, room=room), plain_step(x, p, angle, law, room)
                worst = max(worst, np.abs(a - c - np.round(a - c)).max(), np.abs(b - e).max())
        check(f'{law}: a step equals one written out, also when crushed', worst < 1e-10,
              f'(max diff {worst:.0e})')

    for law in forces.LAWS:
        worst = 0.0
        for x in (pos, crush):
            for big in (dict(pull=0.008, max_move=0.16), dict(pull=1.0, max_move=0.6)):
                a, b = forces.step(x, p, angle, law, **big)[0], plain_step(x, p, angle, law, forces.ROOM, **big)[0]
                worst = max(worst, np.abs(a - b - np.round(a - b)).max())
        check(f'{law}: the same with large pulls and moves', worst < 1e-10, f'(max diff {worst:.0e})')

    # Two magnets, one spacing apart along x
    two, one = np.array([[0.4, 0.5], [0.4 + 1 / np.sqrt(2) / 5, 0.5]]), np.ones((2, 3))
    pull = lambda a, b: forces.moves(two, one, np.array([a, b]), 'magnet', room=0.05)[0][0, 0]
    check('magnet: nose to tail attract, nose to nose repel', pull(0, 0) > 0 > pull(0, np.pi))
    check('magnet: side by side, parallel repel and opposite attract',
          pull(np.pi / 2, np.pi / 2) < 0 < pull(np.pi / 2, -np.pi / 2))

    with get_context('spawn').Pool(4, set_num_threads, (1,)) as pool:
        runs = {law: (x, p) for law, x, p in pool.map(grow, forces.LAWS)}
    result = {}
    for law in forces.LAWS:
        x, p = runs[law]
        result[law] = leftover(x, p)
        near = cKDTree(x, boxsize=1).query(x, 2)[0][:, 1] * np.sqrt(len(x))
        n = result[law][1]
        check(f'{law}: clumps form and particles keep their room',
              n.max() >= 10 and np.median(near) > 0.8 * forces.ROOM,
              f'(largest {n.max()}, median gap to nearest {np.median(near):.2f})')
    e, g = result['electric'][0], result['gravity'][0]
    check('an electric clump shows about one particle outside, a gravity clump many',
          e < 1.6 and g > 5, f'({e:.2f} and {g:.1f})')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
