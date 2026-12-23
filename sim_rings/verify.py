"""
Check the rule, its gradient, and the solved preference values.

    python -m sim_rings.verify          about a minute

Solved values (solved/*.npz; found by gradient descent, see train.py):
  build_22_21_6    22 particles,  21 neighbours, 6 prefs: ring from random starts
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

from sim_minimal import sim, solve
from . import target as T
from .rule import run, run_recorded, gradient
from .train import score

SOLVED = Path(__file__).parent / 'solved'


def load(name):
    d = np.load(SOLVED / f'{name}.npz')
    return d['prefs'], d['target'], float(d['spacing']), int(d['n_nbr']), float(d['tau'])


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

    for name, nudged, need, starts in (('build_22_21_6', False, 0.95, 40),
                                       ('build_60_45_12', False, 0.8, 20),
                                       ('hold_200_21_12', True, 1.0, 3)):
        prefs, target, spacing, n_nbr, tau = load(name)
        s = score(prefs, target, spacing, n_nbr, range(5000, 5000 + starts), tau, nudged)
        good = (s[:, 0] > 0.95).mean()
        check(f"{name}: {'jumbled' if nudged else 'random'} starts end as the ring", good >= need,
              f'({good:.0%} of {starts}, median match {np.median(s[:, 0]):.3f}, '
              f'size x{np.median(s[:, 1]):.2f})')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
