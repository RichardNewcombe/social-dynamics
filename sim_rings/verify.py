"""
Check the rule, its gradient, and the solved preference values.

    python -m sim_rings.verify          a couple of minutes

Solved values (solved/*.npz; found by gradient descent, see train.py):
  build_22_21_3    22 particles,  21 neighbours, 3 prefs: ring from random starts,
                   also under the original 'highest value leads' rule
  build_22_21_6    22 particles,  21 neighbours, 6 prefs: ring from random starts
  build_30_21_6    30 particles,  21 neighbours, 6 prefs: ring from random starts that
                   holds its size, under the original rule (values: 2 decimals)
  build_30_21_12   the same with 12 prefs
  build_60_45_12   60 particles,  45 neighbours, 12 prefs: ring from random starts
  hold_200_21_12   200 particles, 21 neighbours, 12 prefs: repairs a jumbled
                   ring and holds its shape and size; does not build one.
                   Recovered 30 of 30 nudges of 0.3-0.65 spacings, 9 of 10 at 0.8
The 'build' rings keep growing slowly: only their shape is stable.
"""

import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from sim_minimal import fast, sim, solve
from . import target as T
from .rule import run, run_recorded, gradient
from .train import score

SOLVED = Path(__file__).parent / 'solved'


def load(name):
    d = np.load(SOLVED / f'{name}.npz')
    return d['prefs'], d['target'], float(d['spacing']), int(d['n_nbr']), float(d['tau'])


def run_original(x, prefs, steps, h, n_nbr):
    """sim_minimal's own step (one leader per preference, wrap-around world)."""
    prefs = prefs.astype(np.float32)
    for _ in range(steps):
        q = x % 1.0
        start, order = fast._build_grid(q, 1)
        x = fast._step(x, q, prefs, start, order, 1, n_nbr, prefs.shape[1], h)
    return x


def main():
    ok = True

    def check(name, passed, detail=''):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'OK  ' if passed else 'FAIL'} {name} {detail}", flush=True)

    # one step of the same rule in sim_minimal, away from its wrap-around edges
    pos, prefs = sim.init()
    pos = 0.4 + 0.2 * pos
    a = run(pos, prefs.astype(float), 1, sim.STEP_SIZE, 0.3, sim.N_NBR)
    err = np.abs(a - solve.step(pos, prefs, 'softmax', tau=0.3)).max()
    check('one step equals the sim_minimal softmax rule', err < 1e-12, f'(max diff {err:.1e})')

    rng = np.random.default_rng(0)
    x, spacing = T.ring(40)
    near = cKDTree(x).query(x, k=11)[1][:, 1:]
    p, way = rng.uniform(-0.8, 0.8, (40, 3)), rng.normal(size=(40, 3))
    for name, f in (('match', lambda y: T.match_loss(y, x)),
                    ('spacing', lambda y: T.spacing_loss(y, x, near, spacing))):
        path, nbrs = run_recorded(x, p, 12, 0.05 * spacing, 0.2, 15)
        dloss = np.zeros_like(path)
        dloss[-1] = f(path[-1])[1]
        g = (gradient(path, nbrs, p, dloss, 0.05 * spacing, 0.2, 0.0, np.inf) * way).sum()
        up, down = (f(run(x, p + s * 1e-6 * way, 12, 0.05 * spacing, 0.2, 15))[0] for s in (1, -1))
        slope = (up - down) / 2e-6
        check(f'gradient through a 12-step run, {name} loss', abs(g - slope) < 1e-5 * abs(slope),
              f'({g:.8f} vs measured {slope:.8f})')

    prefs, target, spacing, n_nbr, _ = load('build_22_21_3')
    shrink = 0.2                      # leaves room to grow before wrapping round
    m = []
    for s in range(5000, 5040):
        x = 0.5 + shrink * (T.scattered(np.random.default_rng(s), len(target)) - 0.5)
        y = run_original(x, prefs, 5000, 0.05 * shrink * spacing, n_nbr)
        m.append(T.match(y, target))
    good = (np.array(m) > 0.95).mean()
    check('build_22_21_3, original rule: random starts end as the ring', good >= 0.95,
          f'({good:.0%} of 40, median match {np.median(m):.3f})')

    for name, nudged, need, starts in (('build_22_21_3', False, 0.95, 40),
                                       ('build_22_21_6', False, 0.95, 40),
                                       ('build_60_45_12', False, 0.8, 20),
                                       ('hold_200_21_12', True, 1.0, 3)):
        prefs, target, spacing, n_nbr, tau = load(name)
        s = score(prefs, target, spacing, n_nbr, range(5000, 5000 + starts), tau, nudged)
        good = (s[:, 0] > 0.95).mean()
        check(f"{name}: {'jumbled' if nudged else 'random'} starts end as the ring", good >= need,
              f'({good:.0%} of {starts}, median match {np.median(s[:, 0]):.3f}, '
              f'size x{np.median(s[:, 1]):.2f})')
    # the live world shown by the viewer (python -m sim_shapes --rings)
    from .world import RingWorld, RINGS, STEP
    worst = 0.0
    for name in RINGS:
        w = RingWorld(name, copies=2)
        x, w.rule = w.pos.copy(), 'softmax'
        w.step()
        worst = max(worst, np.abs(w.pos - run(x, w.values, 1, STEP * w.spacing, w.tau, w.n_nbr)).max())
    check('viewer: a softmax step equals the rule above', worst < 1e-12, f'(max diff {worst:.0e})')
    w = RingWorld()
    w.pos, w.spacing = 0.5 + shrink * (w.pos - 0.5), shrink * w.spacing
    x = w.pos.copy()
    w.step()
    err = np.abs(w.pos - run_original(x, w.values, 1, STEP * w.spacing, w.n_nbr)).max()
    check('viewer: an original step equals sim_minimal', err < 1e-8, f'(max diff {err:.0e})')
    for name in ('build_30_21_6', 'build_30_21_12'):
        good, change = 0, []
        for s in range(20):
            w = RingWorld(name, seed=s)
            for _ in range(8000):
                w.step()
            good, before = good + (w.matches()[0] > 0.95), T.size(w.pos)
            for _ in range(4000 if s < 5 else 0):
                w.step()
            if s < 5:
                change.append(T.size(w.pos) / before)
        check(f'{name}, original rule: ring from random starts', good >= 18, f'({good} of 20)')
        check('  and it keeps its size', abs(np.median(change) - 1) < 0.1,
              f'(x{np.median(change):.2f} over 4,000 more steps)')
    few = []
    for s in range(10):
        w = RingWorld(seed=s)
        w.n_nbr = 10
        for _ in range(3000):
            w.step()
        few.append(len(w.copies()[1]))
    check('viewer: seeing 10 instead of 21, no ring forms', sum(few) == 0, f'({sum(few)} of 10)')
    w = RingWorld(copies=3)
    w.n_nbr, w.n_copies = 65, 1
    w.reset()
    w.step()
    check('viewer: fewer copies lower the neighbour count to fit', w.n_nbr == 21)
    found = {}
    for separate in (True, False):
        w = RingWorld(copies=10, separate=separate)
        for _ in range(3000):
            w.step()
        found[separate] = len(w.copies()[1])
    check('viewer: 10 separate copies make rings, a mixed crowd does not',
          found[True] >= 6 and found[False] == 0, f'({found[True]} and {found[False]} of 10)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
