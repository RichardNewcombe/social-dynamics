"""
How many preferences does a ring need when nobody sees everyone?

    python -m sim_rings.sweep --workers 14           30 particles that see 21
    python -m sim_rings.sweep --report               results so far, no training

Trains many independent tables for every number of preferences and every tau,
because results vary a lot from seed to seed. Every run is saved when it
finishes (sim_rings/sweeps/, not in git): start the same command again to
carry on after an interruption. On a laptop running on battery, no new runs
start below --min-battery percent.
"""

import argparse
import multiprocessing
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(name, '1')            # one core per run

import numpy as np

from . import target as T
from .rule import _nearest
from .train import score, solve
from .world import _pull

HERE = Path(__file__).parent / 'sweeps'
STARTS = range(3000, 3040)                      # never used in training


def score_original(prefs, target, spacing, n_nbr, seeds, steps=5000):
    """Match per start under the original rule: one leader per preference."""
    who, out = np.empty((len(target), n_nbr), np.int64), []
    for s in seeds:
        x = T.scattered(np.random.default_rng(s), len(target))
        for _ in range(steps):
            _nearest(x, who)
            x = x + 0.05 * spacing * _pull(x, prefs, who, 0.0)
        out.append(T.match(x, target))
    return np.array(out)


def one(job):
    n, n_nbr, k, tau, seconds, seed, path = job
    os.nice(5)                                  # let whoever uses the computer go first
    prefs, target, spacing = solve(n, n_nbr, k, tau, seconds, seed)
    s = score(prefs, target, spacing, n_nbr, STARTS, tau)
    hard = score_original(prefs, target, spacing, n_nbr, STARTS)
    part = path.with_suffix('.part.npz')        # so that a half-written file never counts
    np.savez_compressed(part, prefs=prefs, target=target, spacing=spacing, n_nbr=n_nbr, tau=tau,
                        match=s[:, 0], growth=s[:, 1], match_original=hard)
    part.rename(path)
    return (f'{k:2d} preferences, tau {tau:g}, seed {seed}: rings {(s[:, 0] > 0.95).mean():.0%}, '
            f'median match {np.median(s[:, 0]):.3f}, original rule {(hard > 0.95).mean():.0%}')


def battery():
    """Percent left if running on battery, else 100."""
    if sys.platform != 'darwin':
        return 100
    out = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout
    left = re.search(r'(\d+)%', out)
    return int(left.group(1)) if left and 'Battery Power' in out else 100


def report(folder):
    groups = {}
    for f in sorted(folder.glob('k*_tau*_seed*.npz')):
        if '.part' not in f.name:
            d = np.load(f)
            groups.setdefault((d['prefs'].shape[1], float(d['tau'])), []).append(
                ((d['match'] > 0.95).mean(), np.median(d['match']),
                 (d['match_original'] > 0.95).mean(), np.median(d['growth'])))
    print('prefs   tau  runs | share of random starts that become a ring    | best under   | growth')
    print('                  | best  median  runs over 50%  every run        | original rule|')
    for (k, tau), rows in sorted(groups.items()):
        r = np.array(rows)
        each = ' '.join(f'{100 * v:.0f}' for v in sorted(r[:, 0])[::-1])
        print(f'{k:5d} {tau:5g} {len(r):5d} | {r[:, 0].max():4.0%} {np.median(r[:, 0]):6.0%} '
              f'{(r[:, 0] > 0.5).sum():8d}        [{each}] | {r[:, 2].max():.0%} | x{np.median(r[:, 3]):.1f}')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--n', type=int, default=30, help='particles')
    a.add_argument('--nbrs', type=int, default=21, help='neighbours each particle sees')
    a.add_argument('--prefs', type=int, nargs='+', default=[3, 4, 6, 8, 12])
    a.add_argument('--tau', type=float, nargs='+', default=[0.04, 0.2])
    a.add_argument('--runs', type=int, default=8, help='seeds for each combination')
    a.add_argument('--seconds', type=float, default=250, help='training time of one run')
    a.add_argument('--workers', type=int, default=4)
    a.add_argument('--min-battery', type=int, default=25)
    a.add_argument('--report', action='store_true')
    a = a.parse_args()
    folder = HERE / f'{a.n}_{a.nbrs}_{a.seconds:g}s'
    folder.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report(folder)

    # seed by seed, so that a sweep that is cut short is still balanced
    jobs = [(a.n, a.nbrs, k, tau, a.seconds, seed, folder / f'k{k}_tau{tau:g}_seed{seed}.npz')
            for seed in range(a.runs) for tau in a.tau for k in a.prefs]
    todo = [j for j in jobs if not j[-1].exists()]
    print(f'{len(todo)} of {len(jobs)} runs to do, {a.workers} at a time', flush=True)
    solve(a.n, a.nbrs, 3, 0.1, 0.5, 0)          # compile once, before the workers start
    score_original(np.zeros((a.n, 3)), *T.ring(a.n), a.nbrs, [0], 1)
    t0, done, running = time.time(), 0, set()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        while todo or running:
            while todo and len(running) < a.workers:
                if battery() < a.min_battery:
                    print(f'battery below {a.min_battery}%: no new runs. Start again to carry on.', flush=True)
                    todo = []
                    break
                running.add(pool.submit(one, todo.pop(0)))
            if not running:
                break
            ready, running = wait(running, return_when=FIRST_COMPLETED)
            for f in ready:
                done += 1
                print(f'[{(time.time() - t0) / 60:5.1f} min, {done} done] {f.result()}', flush=True)
    report(folder)


if __name__ == '__main__':
    main()
