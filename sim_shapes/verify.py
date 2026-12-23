"""
Check the shape builder.   python -m sim_shapes.verify    (about a minute)

  1. the solver against SciPy's direct solve, for every partner/length mode
  2. neighbours and remembered partners against brute force
  3. the copy counter: finds 5 copies placed by hand, none in noise
  4. similar partners + strangers build one whole smiley, and it heals
  5. 21 nearest neighbours alone build many partial copies instead
"""

import sys
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from . import core, shapes
from .core import World


def reference(pos, prefs, links, mode):
    """The same step written plainly, solved directly."""
    n, m = links.shape
    i, j = np.repeat(np.arange(n), m), links.ravel()
    i, j = i[i != j], j[i != j]
    v = pos[j] - pos[i]
    d = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    dot = (prefs[i] * prefs[j]).sum(1)
    want = {'preference': np.linalg.norm(prefs[i] - prefs[j], axis=1),
            'two': np.where(dot > 0, core.NEAR, core.FAR),
            'shared': np.full(len(i), core.SPACING)}[mode]
    w = np.full(len(i), core.STIFF)
    f = w * (1 - want / d)
    if mode == 'shared':
        w = core.STIFF * np.maximum(dot, 0)
        f = np.where(dot > 0, w * (1 - want / d), core.PUSH * dot / d)
    force = np.zeros_like(pos)
    np.add.at(force, i, f[:, None] * v)
    np.add.at(force, j, -f[:, None] * v)
    o = np.arange(n)
    a = csc_matrix((np.r_[np.ones(n), w, w, -w, -w],
                    (np.r_[o, i, j, i, j], np.r_[o, i, j, j, i])), shape=(n, n))
    return splu(a).solve(force)


def main():
    ok = True

    def check(name, passed, detail=''):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'OK  ' if passed else 'FAIL'} {name} {detail}", flush=True)

    rng = np.random.default_rng(0)
    small = shapes.make('smiley', 400, rng)

    for mode in core.LENGTHS:
        for dim in (2, 3):
            w = World(small, dim=dim, length=mode, n_nbr=12, strangers=1)
            for _ in range(20):
                w.step()
            links = np.c_[w.nearest(12), w.rng.integers(0, 400, (400, 1))]
            dx, done = core._solve(w.pos, w.prefs, links, core.LENGTHS.index(mode), w.last_move)
            err = np.abs(dx - reference(w.pos, w.prefs, links, mode)).max() / np.abs(dx).max()
            check(f'solver, lengths {mode}, {dim}D', done >= 0 and err < 1e-3, f'(relative error {err:.0e})')

    d = np.linalg.norm(w.pos[:, None] - w.pos[None], axis=2)
    np.fill_diagonal(d, np.inf)
    same = np.array_equal(np.sort(w.nearest(21), 1), np.sort(np.argsort(d, 1)[:, :21], 1))
    check('nearest neighbours match brute force', same)

    seen = rng.integers(0, 400, (400, 10))
    best = core._more_similar(w.best, seen, w.prefs)
    want = []
    for i in range(400):
        c = np.setdiff1d(np.r_[w.best[i], seen[i]], [i])
        gap = np.linalg.norm(w.prefs[c] - w.prefs[i], axis=1)
        want.append(np.sort(gap)[:core.N_KEEP])
    got = np.linalg.norm(w.prefs[best] - w.prefs[:, None], axis=2)
    check('remembered partners match brute force', np.allclose(got, np.array(want)))

    p = shapes.make('smiley', 2000, rng)
    w = World(p)
    check('no copies found in a random start', len(w.copies()[1]) == 0)
    centres = np.array([[0, 0], [3, 0], [0, 3], [3, 3], [6, 0]])
    which, turn = rng.integers(0, 5, 2000), rng.uniform(0, 6, 5)
    rot = np.stack([[[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]] for t in turn])
    rot[1, 0] *= -1                                    # one of them mirrored
    w.pos = np.einsum('na,nab->nb', p, rot[which]) + centres[which]
    check('finds 5 copies placed by hand', len(w.copies()[1]) == 5, str(w.copies()[1]))

    for name, dim in (('smiley', 2), ('square', 2), ('word', 2), ('knot', 3)):
        w = World(shapes.make(name, 2000, rng), dim=dim, partners='similar', strangers=2)
        for _ in range(400 if name == 'word' else 200):
            w.step()
        built = w.misfit()
        w.scatter()
        hurt = w.misfit()
        for _ in range(400 if name == 'word' else 200):
            w.step()
        # a letter's stroke can fold over and stay stuck, so words get some slack
        limit, copies = (0.1, 3) if name == 'word' else (0.01, 1)
        check(f'{name} builds and heals', built < limit and hurt > 0.2 and w.misfit() < limit
              and len(w.copies()[1]) <= copies, f'({len(w.copies()[1])} copy, misfit {built:.3f} -> scattered {hurt:.3f} -> {w.misfit():.3f})')

    w = World(p)
    for _ in range(300):
        w.step()
    size = w.copies()[1]
    check('21 nearest alone: many partial copies', len(size) >= 5 and w.misfit() > 0.4,
          f'({len(size)} copies of {size.min()}-{size.max()} particles, misfit {w.misfit():.2f})')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
