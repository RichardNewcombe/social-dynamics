"""
Check the optional step variants in solve.py.

    python -m sim_minimal.verify_solve [steps]

  1. all switches off is bit-identical to fast.step (and to sim.step)
  2. the direct one-sided 'highest' maths agrees with fast.step
  3. links match a plain NumPy version of each rule
  4. mutual pulls leave the net momentum at zero
  5. mutual + solve never raises the energy while links are held fixed
"""

import sys
import numpy as np

from . import sim, fast, solve
from .sim import K, N_NBR


def numpy_links(pos, prefs, rule):
    """Leaders and weights by brute force, and which particles have a clear
    21st neighbour (not tied with the 22nd, so the neighbour set is unique)."""
    q = pos % 1.0
    v = q[None] - q[:, None]
    v -= np.round(v)
    d2 = (v ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)      # by index: particles can coincide exactly
    order = np.argpartition(d2, (N_NBR - 1, N_NBR), axis=1)
    edge = np.sqrt(np.take_along_axis(d2, order[:, N_NBR - 1:N_NBR + 1], 1))
    clear = edge[:, 1] - edge[:, 0] > 1e-12
    nbrs = order[:, :N_NBR]
    if rule == 'highest':
        lead = np.take_along_axis(nbrs, prefs[nbrs].argmax(1), 1)
        return lead, (prefs * prefs[lead, np.arange(K)]).astype(np.float64), clear
    p = prefs.astype(np.float64)
    prod = p[:, None] * p[nbrs]
    lead = np.concatenate([np.take_along_axis(nbrs, prod.argmax(1), 1),
                           np.take_along_axis(nbrs, prod.argmin(1), 1)], 1)
    k = np.tile(np.arange(K), 2)
    return lead, p[:, k] * p[lead, k], clear


def main(steps=300):
    ok = True

    def check(name, passed, detail=''):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'OK  ' if passed else 'FAIL'} {name} {detail}")

    pos, prefs = sim.init()
    a = b = c = pos
    same = True
    for _ in range(steps):
        a, b, c = solve.step(a, prefs), fast.step(b, prefs), sim.step(c, prefs)
        same &= np.array_equal(a, b) and np.array_equal(b, c)
    check(f'defaults bit-identical to fast.step and sim.step for {steps} steps', same)

    lead, w = solve.links(a, prefs)
    d = a + solve.move_direct(a, lead, w, False) - fast.step(a, prefs)
    err = np.abs(d - np.round(d)).max()
    check('direct maths agrees with fast.step', err < 1e-14, f'(max diff {err:.1e})')

    for rule in solve.RULES:
        for mutual in (False, True):
            for solved in (False, True):
                p, links_ok, momentum, rise = pos, True, 0.0, -np.inf
                tied = tested = 0
                move = solve.move_solved if solved else solve.move_direct
                for t in range(steps):
                    lead, w = solve.links(p, prefs, rule)
                    if t % 50 == 0:
                        l2, w2, ok_i = numpy_links(p, prefs, rule)
                        links_ok &= (np.array_equal(lead[ok_i], l2[ok_i])
                                     and np.array_equal(w[ok_i], w2[ok_i]))
                        tied, tested = tied + (~ok_i).sum(), tested + len(ok_i)
                    dx = move(p, lead, w, mutual)
                    new = (p + dx) % 1.0
                    momentum = max(momentum, np.abs(dx.sum(0)).max())
                    rise = max(rise, solve.energy(new, lead, w) - solve.energy(p, lead, w))
                    p = new
                name = solve.describe(rule, mutual, solved)
                check(f'{name}: links match NumPy', links_ok and np.isfinite(p).all(),
                      f'({tied} of {tested} skipped: tied distances)')
                if mutual:
                    check(f'{name}: zero net momentum', momentum < 1e-10, f'({momentum:.1e})')
                if mutual and solved:
                    check(f'{name}: energy never rises with links fixed', rise <= 1e-7,
                          f'(largest change {rise:+.1e})')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 300))
