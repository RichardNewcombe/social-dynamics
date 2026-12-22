"""
Compare the step variants in sim_minimal/solve.py over time.

Run:  python -m analysis.variants [steps] [seeds]     (default 2000 2)
Writes analysis/out/variants.png and prints a summary. Runs in parallel.

  A  neighbourhood compatibility: mean own . other preference product
     over the 21 neighbours (0 = random mix)
  B  movement per step
  C  energy change per step with the links held fixed (the moves themselves)
  D  energy change from links switching to new leaders
     (C + D is the whole change in energy; the split is exact)

"Empty area" in the summary is the share of the torus farther than 0.1 from
every cluster (particles linked within 0.02, at least 5 members), next to the
same number of random centres with the same closest spacing. More than random
means clusters gather into chains; less means they spread out evenly.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from sim_minimal import sim, solve

OUT = os.path.join(os.path.dirname(__file__), 'out')
R_LINK, MIN_SIZE, R_EMPTY = 0.02, 5, 0.1
EVERY = 5          # record every EVERY steps after the first 100
VARIANTS = [       # (rule, mutual, solve), colour
    (('highest', False, False), '#257de0'),
    (('highest', True, True), '#00b894'),
    (('bestworst', False, False), '#f47230'),
    (('bestworst', True, True), '#6a4ce2'),
]


def compatibility(pos, prefs):
    q, p = pos % 1.0, prefs.astype(np.float64)
    nbrs = cKDTree(q, boxsize=1.0).query(q, k=sim.N_NBR + 1)[1][:, 1:]
    return (p[:, None] * p[nbrs]).sum(-1).mean()


def cluster_centres(pos):
    q = pos % 1.0
    pairs = cKDTree(q, boxsize=1.0).query_pairs(R_LINK, output_type='ndarray')
    n, lab = connected_components(
        coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(q), len(q))), directed=False)
    out = []
    for c in np.nonzero(np.bincount(lab, minlength=n) >= MIN_SIZE)[0]:
        m = q[lab == c]
        out.append((m[0] + (m - m[0] - np.round(m - m[0])).mean(0)) % 1.0)
    return np.array(out)


def empty_area(centres, grid=80):
    g = np.stack(np.meshgrid(*[np.arange(grid) / grid] * 2), -1).reshape(-1, 2)
    return (cKDTree(centres, boxsize=1.0).query(g)[0] > R_EMPTY).mean()


def empty_vs_random(centres, reps=200):
    """(measured, random mean, p): p = chance of random placement being as empty."""
    near = np.percentile(cKDTree(centres, boxsize=1.0).query(centres, k=2)[0][:, 1], 5)
    rng, null = np.random.default_rng(1), []
    for _ in range(reps):
        c = []
        while len(c) < len(centres):
            x = rng.random(2)
            if c:
                d = np.array(c) - x
                d -= np.round(d)
                if (d ** 2).sum(1).min() < near ** 2:
                    continue
            c.append(x)
        null.append(empty_area(np.array(c)))
    real, null = empty_area(centres), np.array(null)
    return real, null.mean(), ((null >= real).sum() + 1) / (reps + 1)


def run(job):
    (rule, mutual, solved), seed, steps = job
    pos, prefs = sim.init(seed)
    move = solve.move_solved if solved else solve.move_direct
    rows = []
    lead, w = solve.links(pos, prefs, rule)
    for t in range(1, steps + 1):
        dx = move(pos, lead, w, mutual)
        new = (pos + dx) % 1.0
        lead2, w2 = solve.links(new, prefs, rule)
        if t <= 100 or t % EVERY == 0:
            before, held = solve.energy(pos, lead, w), solve.energy(new, lead, w)
            rows.append((t, compatibility(pos, prefs), np.linalg.norm(dx, axis=1).mean(),
                         held - before, solve.energy(new, lead2, w2) - held))
        pos, lead, w = new, lead2, w2
    centres = cluster_centres(pos)
    return np.array(rows), len(centres), empty_vs_random(centres)


def plot(results, steps, seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('A. Neighbourhood compatibility', 1, 1, 'mean over 21 neighbours'),
              ('B. Movement per step', 2, 1e3, 'x 0.001 of the box'),
              ('C. Energy change, links held fixed', 3, 1e3, 'per particle per step (x 0.001)'),
              ('D. Energy change, links switching', 4, 1e3, 'per particle per step (x 0.001)')]
    edges = np.unique(np.logspace(0, np.log10(steps + 1), 34).astype(int))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (title, col, scale, ylabel) in zip(axes.ravel(), panels):
        for variant, colour in VARIANTS:
            t = results[variant][0][0][:, 0]
            y = np.mean([r[0][:, col] for r in results[variant]], 0) * scale
            bins = [(t >= a) & (t < b) for a, b in zip(edges[:-1], edges[1:])]
            bins = [b for b in bins if b.any()]
            ax.plot([t[b].mean() for b in bins], [y[b].mean() for b in bins],
                    color=colour, lw=2, label=solve.describe(*variant))
        ax.set_xscale('log')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlabel('step (log scale)')
        ax.set_ylabel(ylabel)
        ax.axhline(0, color='#999', lw=1)
        ax.grid(color='#e6e6e6')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f'Step variants, mean of {seeds} seed(s)', x=0.01, ha='left')
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'variants.png'), dpi=110)


def main(steps=2000, seeds=2):
    jobs = [(v, 42 + s, steps) for v, _ in VARIANTS for s in range(seeds)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        done = list(pool.map(run, jobs))
    results = {}
    for (variant, seed, _), r in zip(jobs, done):
        results.setdefault(variant, []).append(r)
        last = r[0][r[0][:, 0] > 0.8 * steps].mean(0)
        real, null, p = r[2]
        print(f"{solve.describe(*variant):36s} seed {seed}  compatibility {last[1]:.2f}  "
              f"move {1e3 * last[2]:.2f}e-3  dE fixed {1e3 * last[3]:+.2f}e-3 "
              f"switch {1e3 * last[4]:+.2f}e-3  clusters {r[1]}  "
              f"empty area {real:.0%} (random {null:.0%}, p={p:.3f})")
    plot(results, steps, seeds)
    print('wrote', os.path.join(OUT, 'variants.png'))


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:3]))
