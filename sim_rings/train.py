"""
Find preference values that make the softmax rule form a ring.

    python -m sim_rings.train --n 22 --nbrs 21 --prefs 6 --seconds 90
    python -m sim_rings.train --n 22 --nbrs 21 --prefs 3 --tau 0.04 --seconds 250
    python -m sim_rings.train --n 60 --nbrs 45 --prefs 12 --seconds 400

Two stages, both changing nothing but the preferences:
  1. flow matching: at every level of scrambling, make each particle's single
     step point toward its place in the ring
  2. whole runs: follow the system from scrambled starts and use the gradient
     through the run, so that the steps add up to a ring and it stays one

tau is how blurred the choice of leader is (0 = the original rule). Three
preferences need a sharp choice: 0.02-0.04 worked, 0.3 did not.
Results depend on the seed (three 250-second runs: 98%, 68% and 42% of starts),
so try a few.

--start nudged trains only the repair of a jumbled ring (stage 2 only).
"""

import argparse
import time
import numpy as np
from scipy.spatial import cKDTree

from . import target as T
from .rule import run, run_recorded, gradient

TAU = 0.3


class Adam:
    def __init__(self, prefs, rate, decay):
        self.p, self.rate, self.decay = prefs.copy(), rate, decay
        self.m, self.v, self.t = np.zeros_like(prefs), np.zeros_like(prefs), 0
        self.mean = prefs.copy()                # running average: less noisy

    def step(self, g, done):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = self.decay * self.v + (1 - self.decay) * g * g
        m, v = self.m / (1 - 0.9 ** self.t), self.v / (1 - self.decay ** self.t)
        self.p = np.clip(self.p - self.rate * (1 - 0.95 * done) * m / (np.sqrt(v) + 1e-9), -1, 1)
        self.mean = 0.98 * self.mean + 0.02 * self.p


def resized(x, target):
    """Same shape at the target's size: the rule has no length scale."""
    return 0.5 + (x - x.mean(0)) * T.size(target) / max(T.size(x), 1e-9)


def flow_match(prefs, target, spacing, n_nbr, seconds, tau=TAU, seed=0, batch=8, pool=64):
    rng, n, h = np.random.default_rng(seed), len(target), 0.05 * spacing
    opt = Adam(prefs, 0.012, 0.99)

    def start(done):                            # more and more scrambled
        s = rng.random() * min(1, 0.15 + 1.2 * done)
        return (1 - s) * target + s * T.scattered(rng, n)
    states, t0 = [start(0) for _ in range(pool)], time.time()
    while (done := (time.time() - t0) / seconds) < 1:
        g = np.zeros_like(prefs)
        for b in range(batch):
            q = int(rng.integers(pool))         # half are states it reached itself
            x = states[q] if b % 2 else start(done)
            path, nbrs = run_recorded(x, opt.p, 1, h, tau, n_nbr)
            want = (T.places(x, target) - x) / spacing
            want = 0.5 * want / np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1)
            dloss = np.zeros_like(path)
            dloss[1] = 2 * ((path[1] - x) / h - want) / n
            g += gradient(path, nbrs, opt.p, dloss, h, tau, 0.15 * spacing) / h
            if b % 2:
                states[q] = (start(done) if rng.random() < 0.012 else
                             resized(run(x, opt.p, 8, h, tau, n_nbr), target))
        opt.step(g, done)
    return opt.mean


def whole_runs(prefs, target, spacing, n_nbr, seconds, tau=TAU, seed=0, nudged=False,
               steps=80, batch=4, pool=32, growth=2.0, detail=0.3):
    """Returns several candidate preference tables from the later part of training."""
    rng, n, h = np.random.default_rng(seed + 9), len(target), 0.1 * spacing
    near = cKDTree(target).query(target, k=min(n - 1, 21) + 1)[1][:, 1:]
    opt, sizes, kept = Adam(prefs, 0.01, 0.98), [], []

    def start():
        if nudged:
            return target + spacing * rng.uniform(0.05, 0.8) * rng.normal(size=target.shape)
        s = 1.0 if rng.random() < 0.6 else rng.random()
        return (1 - s) * target + s * T.scattered(rng, n)
    states, age, t0 = [start() for _ in range(pool)], np.zeros(pool), time.time()
    while (done := (time.time() - t0) / seconds) < 1:
        g = np.zeros_like(prefs)
        for q in rng.choice(pool, batch, replace=False):
            if age[q] >= 3 + int((60 if nudged else 12) * done) or rng.random() < 0.03:
                states[q], age[q] = start(), 0
            path, nbrs = run_recorded(states[q], opt.p, steps, h, tau, n_nbr)
            dloss = np.zeros_like(path)
            for t in range(20, steps + 1, 20):
                x = path[t]
                miss, slope = T.match_loss(x, target)
                grown = np.log(T.size(x) / T.size(path[0]))
                dloss[t] = (t / steps * slope
                            + 2 * growth * grown * (x - x.mean(0)) / (n * T.size(x) ** 2))
                if miss < 0.15:                 # close: also get the spacing right
                    dloss[t] += detail * T.spacing_loss(x, target, near, spacing)[1]
            one = gradient(path, nbrs, opt.p, dloss * spacing, h, tau, 0.15 * spacing)
            norm = np.linalg.norm(one)
            sizes = (sizes + [norm])[-200:]
            g += one * min(1, 2 * np.median(sizes) / max(norm, 1e-12))
            states[q], age[q] = resized(path[-1], target), age[q] + 1
        opt.step(g, done)
        if done > 0.4 + 0.2 * len(kept):
            kept.append(opt.mean.copy())
    return kept + [opt.mean]


def score(prefs, target, spacing, n_nbr, seeds, tau=TAU, nudged=False, steps=5000):
    """(match, size relative to the start) for each start. Nudged starts move
    every particle by about half a spacing."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        x = (target + 0.5 * spacing * rng.normal(size=target.shape) if nudged
             else T.scattered(rng, len(target)))
        y = run(x, prefs, steps, 0.05 * spacing, tau, n_nbr)
        out.append((T.match(y, target), T.size(y) / T.size(x)))
    return np.array(out)


def solve(n, n_nbr, k_dims, tau, seconds, seed, nudged=False):
    """Train one table of preferences. Returns (prefs, target, spacing)."""
    target, spacing = T.ring(n)
    prefs = np.random.default_rng(seed).uniform(-0.8, 0.8, (n, k_dims))
    if not nudged:
        prefs = flow_match(prefs, target, spacing, n_nbr, seconds * 0.25, tau, seed)
    kept = whole_runs(prefs, target, spacing, n_nbr, seconds * (1 if nudged else 0.75),
                      tau, seed, nudged)
    # choose on some starts; report on others
    best = max(kept, key=lambda p: score(p, target, spacing, n_nbr, range(700, 712),
                                         tau, nudged)[:, 0].mean())
    return best, target, spacing


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--n', type=int, default=22, help='particles')
    a.add_argument('--nbrs', type=int, default=21, help='neighbours each particle sees')
    a.add_argument('--prefs', type=int, default=6, help='preferences per particle')
    a.add_argument('--start', choices=('random', 'nudged'), default='random')
    a.add_argument('--tau', type=float, default=TAU, help='softmax temperature')
    a.add_argument('--seconds', type=float, default=90)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--out', help='save the values here (.npz)')
    a = a.parse_args()
    if not 1 <= a.nbrs < a.n:
        raise SystemExit('--nbrs must be at least 1 and smaller than --n')
    nudged = a.start == 'nudged'
    best, target, spacing = solve(a.n, a.nbrs, a.prefs, a.tau, a.seconds, a.seed, nudged)
    s = score(best, target, spacing, a.nbrs, range(3000, 3040), a.tau, nudged)
    print(f'{a.n} particles, {a.nbrs} neighbours, {a.prefs} preferences: '
          f'{(s[:, 0] > 0.95).mean():.0%} of 40 new {a.start} starts end as the ring '
          f'(median match {np.median(s[:, 0]):.3f}, size x{np.median(s[:, 1]):.2f})')
    if a.out:
        np.savez_compressed(a.out, prefs=best, target=target, spacing=spacing, n_nbr=a.nbrs, tau=a.tau)


if __name__ == '__main__':
    main()
