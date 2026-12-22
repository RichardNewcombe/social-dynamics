"""
Experiment 1: measure the cluster-level ("coarse-grained") interaction rule.

Run:  python -m analysis.coarse [n_seeds] [burn_in] [n_windows]
Writes plots and a text summary to analysis/out/.

Clusters = particles linked within R_LINK of each other (on the torus),
recomputed at the start of each window of W steps and held fixed for the
window. A cluster's drift over the window splits exactly into
    internal  moves toward leaders inside the same cluster
    external  moves toward (or away from) leaders in other clusters
because every particle's move is the sum of its 3 leader pulls.

Questions it answers:
  A  Do clusters close off? (open valence = neighbour slots pointing outside)
     How much of a cluster's drift comes from outside, open vs closed?
  B  Seen from outside, does a cluster lead through its top member
     (leader type = max)? How diverse are clusters' max vs mean preferences?
  C  Is cluster motion self-propelled (persistent) or diffusive?
  D  Are clusters an "ideal gas": no spatial or velocity correlation
     between clusters beyond contact?
"""

import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sim_minimal import sim, fast
from sim_minimal.sim import N, K, STEP_SIZE
from analysis.stability import step_info, wrap

OUT = os.path.join(os.path.dirname(__file__), 'out')
R_LINK = float(os.environ.get('R_LINK', 0.02))   # cluster linking distance
W = 50            # window length (steps)
MIN_SIZE = 5      # clusters smaller than this are ignored in per-cluster stats


def find_clusters(q):
    pairs = cKDTree(q, boxsize=1.0).query_pairs(R_LINK, output_type='ndarray')
    a = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N, N))
    return connected_components(a, directed=False)[1]


def centroids(q, lab, n_lab):
    """Torus-safe centroids: offsets from one reference member per cluster."""
    ref = np.zeros(n_lab, int)
    ref[lab] = np.arange(N)                      # any member works
    off = wrap(q - q[ref[lab]])
    size = np.bincount(lab, minlength=n_lab)
    c = np.stack([np.bincount(lab, off[:, d], n_lab) for d in (0, 1)], 1)
    return (q[ref] + c / np.maximum(size, 1)[:, None]) % 1.0


def run_seed(seed, burn_in, n_windows):
    pos, prefs = sim.init(seed)
    for _ in range(burn_in):
        pos = fast.step(pos, prefs)
    p = prefs.astype(np.float64)

    rows = []          # one per (window, cluster) with size >= MIN_SIZE
    links = []         # external leader links: (hits cluster max?, dim)
    inlinks = []       # internal leader links: hits own-cluster max?
    pair_rows = []     # (distance, cos of drift directions) for cluster pairs
    centres_all = []   # cluster centres per window, for g(r)
    prev = None        # (labels, drift) of previous window, for persistence

    for w in range(n_windows):
        q = pos % 1.0
        lab = find_clusters(q)
        n_lab = lab.max() + 1
        size = np.bincount(lab, minlength=n_lab)
        cen = centroids(q, lab, n_lab)

        # Per-cluster preference summaries
        pmax = np.full((n_lab, K), -np.inf)
        pmin = np.full((n_lab, K), np.inf)
        for k in range(K):
            np.maximum.at(pmax[:, k], lab, p[:, k])
            np.minimum.at(pmin[:, k], lab, p[:, k])
        pmean = np.stack([np.bincount(lab, p[:, k], n_lab) for k in range(K)], 1) / size[:, None]
        psq = np.stack([np.bincount(lab, p[:, k] ** 2, n_lab) for k in range(K)], 1) / size[:, None]
        pstd = np.sqrt(np.maximum(psq - pmean ** 2, 0)).mean(1)
        argmax_member = np.full((n_lab, K), -1)
        for k in range(K):
            is_top = p[:, k] == pmax[lab, k]
            argmax_member[lab[is_top], k] = np.nonzero(is_top)[0]

        drift_int = np.zeros((N, 2))
        drift_ext = np.zeros((N, 2))
        open_slots = np.zeros(N)
        for t in range(W):
            new_pos, nbrs, best, compat = step_info(pos, prefs)
            d = wrap(pos[best] - pos[:, None, :])                 # (N, K, 2)
            dist = np.maximum(np.sqrt((d ** 2).sum(-1)), 1e-12)
            pull = STEP_SIZE * compat[..., None] * d / dist[..., None]
            inside = lab[best] == lab[:, None]                     # (N, K)
            drift_int += (pull * inside[..., None]).sum(1)
            drift_ext += (pull * ~inside[..., None]).sum(1)
            if t == 0:
                open_slots = (lab[nbrs] != lab[:, None]).sum(1)
                for k in range(K):
                    b = best[:, k]
                    ext = ~inside[:, k] & (size[lab[b]] >= MIN_SIZE)
                    links += [(h, k) for h in (b[ext] == argmax_member[lab[b[ext]], k])]
                    own = inside[:, k] & (size[lab] >= MIN_SIZE)
                    inlinks += list(b[own] == argmax_member[lab[own], k])
            pos = new_pos

        sum_c = lambda v: np.stack([np.bincount(lab, v[:, d], n_lab) for d in (0, 1)], 1) / size[:, None]
        I, E = sum_c(drift_int), sum_c(drift_ext)
        valence = np.bincount(lab, open_slots, n_lab)
        D = I + E

        big = np.nonzero(size >= MIN_SIZE)[0]
        centres_all.append(cen[big])

        # Persistence: same cluster next window = >=80% of members together
        if prev is not None:
            plab, pD, pbig = prev
            for c in pbig:
                mem = plab == c
                new_l, cnt = np.unique(lab[mem], return_counts=True)
                j = new_l[cnt.argmax()]
                if cnt.max() >= 0.8 * mem.sum() and size[j] >= MIN_SIZE and abs(size[j] - mem.sum()) <= 0.2 * mem.sum():
                    a, b = pD[c], D[j]
                    na, nb = np.linalg.norm(a), np.linalg.norm(b)
                    if na > 0 and nb > 0:
                        rows_persist.append(a @ b / (na * nb))
        prev = (lab.copy(), D.copy(), big)

        # Pairwise drift correlation vs distance
        if len(big) > 1:
            cb = cen[big]
            dd = wrap(cb[:, None] - cb[None])
            r = np.sqrt((dd ** 2).sum(-1))
            nd = D[big] / np.maximum(np.linalg.norm(D[big], axis=1, keepdims=True), 1e-15)
            cs = nd @ nd.T
            iu = np.triu_indices(len(big), 1)
            pair_rows.append(np.stack([r[iu], cs[iu]], 1))

        for c in big:
            rows.append((size[c], valence[c], np.linalg.norm(I[c]), np.linalg.norm(E[c]),
                         np.linalg.norm(D[c]), pstd[c], *pmax[c], *pmean[c]))

    return rows, links, inlinks, pair_rows, centres_all


rows_persist = []


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    burn_in = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    n_windows = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    os.makedirs(OUT, exist_ok=True)
    rows, links, inlinks, pairs, cents = [], [], [], [], []
    for s in range(n_seeds):
        r, l, il, pr, ce = run_seed(sim.SEED + s, burn_in, n_windows)
        rows += r; links += l; inlinks += il; pairs += pr; cents += ce
        print(f'seed {sim.SEED + s} done', flush=True)

    R = np.array(rows)
    size, val, I, E, D, pstd = R[:, :6].T
    pmax, pmean = R[:, 6:9], R[:, 9:12]
    closed = val == 0
    L = np.array(links)
    P = np.concatenate(pairs)
    pers = np.array(rows_persist)

    out = []
    pr = out.append
    pr(f'{n_seeds} seeds, burn-in {burn_in}, {n_windows} windows of {W} steps, '
       f'clusters linked within {R_LINK}, size >= {MIN_SIZE}: {len(R)} cluster-windows')
    pr('\nA. Closure and outside drive')
    pr(f'  closed clusters (no neighbour slot points outside): {closed.mean():.0%}')
    for name, sel in (('closed', closed), ('open', ~closed)):
        share = (E[sel] ** 2).sum() / ((E[sel] ** 2).sum() + (I[sel] ** 2).sum())
        pr(f'  {name:6s}: n={sel.sum():5d}  median |internal| {np.median(I[sel]):.2e}  '
           f'median |external| {np.median(E[sel]):.2e}  external share of drive power {share:.1%}')
    for lo, hi in ((5, 15), (15, 25), (25, 40), (40, 1e9)):
        sel = (size >= lo) & (size < hi)
        if sel.sum():
            pr(f'  size {lo:>3.0f}-{hi if hi < 1e9 else "":<4}: n={sel.sum():5d}  closed {closed[sel].mean():5.0%}  '
               f'median open slots/member {np.median(val[sel] / size[sel]):.2f}')
    pr('\nB. How a cluster looks from outside')
    if len(L):
        pr(f'  external leader links into clusters: {len(L)}; '
           f'fraction landing on that cluster\'s top member in that dim: {L[:, 0].mean():.0%}')
    pr(f'  internal leader links landing on own cluster\'s top member: {np.mean(inlinks):.0%}')
    big = size >= 15
    pr(f'  clusters of size >= 15: max pref per dim  mean {pmax[big].mean():.3f}  '
       f'spread across clusters (sd) {pmax[big].std():.3f}')
    pr(f'                          mean pref per dim mean {pmean[big].mean():.3f}  '
       f'spread across clusters (sd) {pmean[big].std():.3f}')
    pr(f'  within-cluster pref sd {np.median(pstd[big]):.3f} (whole population: {np.sqrt(1/3):.3f})')
    pr('\nC. Persistence of cluster drift between consecutive windows')
    pr(f'  matched cluster pairs: {len(pers)}; mean cos(drift_w, drift_w+1) {pers.mean():.3f} '
       f'(0 = random walk, 1 = straight travel)')
    pr(f'  median drift per window {np.median(D):.2e} vs. one particle step {STEP_SIZE} x {W} = {STEP_SIZE * W:.2f} max')
    pr('\nD. Clusters as a gas: drift correlation between cluster pairs by distance')
    edges = [0, 0.03, 0.06, 0.1, 0.2, 0.35, 0.71]
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (P[:, 0] >= a) & (P[:, 0] < b)
        if sel.sum() > 20:
            pr(f'  distance {a:.2f}-{b:.2f}: pairs {sel.sum():7d}  mean cos(drift) {P[sel, 1].mean():+.3f} '
               f'+- {P[sel, 1].std() / np.sqrt(sel.sum()):.3f}')
    # g(r) of centres
    gr_edges = np.linspace(0, 0.3, 31)
    counts = np.zeros(len(gr_edges) - 1); norm = 0.0
    for c in cents:
        if len(c) < 2:
            continue
        dd = wrap(c[:, None] - c[None]); r = np.sqrt((dd ** 2).sum(-1))[np.triu_indices(len(c), 1)]
        counts += np.histogram(r, gr_edges)[0]
        norm += len(c) * (len(c) - 1) / 2
    ann = np.pi * (gr_edges[1:] ** 2 - gr_edges[:-1] ** 2)
    g = counts / (norm * ann)
    pr('  pair correlation g(r) of cluster centres (1 = no correlation): ' +
       ' '.join(f'{gr_edges[i]:.2f}:{g[i]:.2f}' for i in range(0, 30, 3)))
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(OUT, 'coarse_summary.txt'), 'w') as f:
        f.write(text + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    ax[0].scatter(val / size, E / np.maximum(I + E, 1e-15), s=3, alpha=0.3)
    ax[0].set_xlabel('open neighbour slots per member'); ax[0].set_ylabel('|external| / (|internal| + |external|)')
    ax[0].set_title('A. Outside drive vs openness')
    ax[1].hist(pmax[big].ravel(), 40, alpha=0.6, label='cluster max pref', density=True)
    ax[1].hist(pmean[big].ravel(), 40, alpha=0.6, label='cluster mean pref', density=True)
    ax[1].set_title('B. Cluster types, size >= 15 (all dims)'); ax[1].legend()
    ax[2].hist(pers, 40); ax[2].set_title('C. cos(drift in window w, w+1)')
    mids, means = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (P[:, 0] >= a) & (P[:, 0] < b)
        if sel.sum() > 20:
            mids.append((a + b) / 2); means.append(P[sel, 1].mean())
    ax[3].plot(mids, means, 'o-', label='drift correlation')
    ax[3].plot((gr_edges[1:] + gr_edges[:-1]) / 2, g - 1, '.-', label='g(r) - 1')
    ax[3].axhline(0, color='k', lw=0.5); ax[3].set_xlabel('distance between cluster centres')
    ax[3].set_title('D. Correlations between clusters'); ax[3].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'coarse.png'), dpi=110)
    print('plots in', OUT)


if __name__ == '__main__':
    main()
