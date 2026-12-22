"""
Stability analysis for sim_minimal: which preference vectors end up in
stable, local configurations and which keep travelling or colliding?

Run:  python -m analysis.stability [n_seeds] [burn_in] [record]
Writes plots and a summary table to analysis/out/.

Per particle, over the recording window, it measures:
  step      mean distance moved per step
  straight  net displacement / path length over 500-step windows
            (0 = jittering in place, 1 = travelling in a straight line)
  comove    displacement relative to the particle's starting neighbours
            over 500 steps (low = moves with its group, even if the group
            travels)
  persist   fraction of the 21 neighbours still neighbours 100 steps later
  switches  leader changes (any of the 3 dims) per 100 steps
  alpha     slope of log mean-squared-displacement vs log lag (lag 20-500):
            ~0 trapped, ~1 random wandering, ~2 straight travel
  led_by    mean number of particles that pick this one as a leader
  sign_ok   fraction of steps where sign(compat) == sign(own pref)
"""

import os
import sys
import time

import numpy as np
from numba import njit, prange

from sim_minimal import sim, fast
from sim_minimal.sim import N, K, N_NBR, STEP_SIZE

OUT = os.path.join(os.path.dirname(__file__), 'out')
W_DISP = 500      # window for straightness / co-moving displacement
LAG_NBR = 100     # lag for neighbour persistence
MSD_EVERY = 10    # sample spacing for MSD


@njit(parallel=True, cache=True)
def _step_info(pos, q, prefs, start, order, g, n_nbr, k_dims, step_size):
    """fast._step, but also returns neighbours, leaders and compat."""
    n = pos.shape[0]
    new_pos = np.empty_like(pos)
    nbrs = np.empty((n, n_nbr), np.int64)
    best = np.empty((n, k_dims), np.int64)
    compat = np.empty((n, k_dims), np.float64)
    for blk in prange((n + fast.BLOCK - 1) // fast.BLOCK):
        bd = np.empty(n_nbr)
        bi = np.empty(n_nbr, np.int64)
        for i in range(blk * fast.BLOCK, min(n, (blk + 1) * fast.BLOCK)):
            fast._knn(i, q, start, order, g, bd, bi)
            fast._move(i, pos, prefs, bi, k_dims, step_size, new_pos)
            for m in range(n_nbr):
                nbrs[i, m] = bi[m]
            for kk in range(k_dims):
                b = bi[0]
                bv = prefs[b, kk]
                for m in range(1, n_nbr):
                    v = prefs[bi[m], kk]
                    if v > bv:
                        bv = v
                        b = bi[m]
                best[i, kk] = b
                compat[i, kk] = np.float64(prefs[i, kk] * prefs[b, kk])
    return new_pos, nbrs, best, compat


def step_info(pos, prefs):
    q = pos % 1.0
    start, order = fast._build_grid(q, fast.G)
    return _step_info(pos, q, prefs, start, order, fast.G, N_NBR, K, STEP_SIZE)


@njit(parallel=True, cache=True)
def _overlap(a, b):
    """Per row: fraction of a's entries also in b's row."""
    n, m = a.shape
    out = np.empty(n)
    for i in prange(n):
        c = 0
        for x in range(m):
            for y in range(m):
                if a[i, x] == b[i, y]:
                    c += 1
                    break
        out[i] = c / m
    return out


def wrap(d):
    return d - np.round(d)


def run_seed(seed, burn_in, record):
    pos, prefs = sim.init(seed)
    for _ in range(burn_in):
        pos = fast.step(pos, prefs)

    unwrapped = pos.copy()
    path = np.zeros(N)
    switches = np.zeros(N)
    led_by = np.zeros(N)
    sign_ok = np.zeros(N)
    own_sign = np.sign(prefs).astype(np.float64)

    straight_sum, comove_sum, n_disp = np.zeros(N), np.zeros(N), 0
    persist_sum, n_persist = np.zeros(N), 0
    msd_traj = []

    _, nbrs, best, _ = step_info(pos, prefs)
    w_x0, w_path0, w_nbrs = unwrapped.copy(), path.copy(), nbrs.copy()
    p_nbrs = nbrs.copy()
    prev_best = best

    for t in range(record):
        new_pos, nbrs, best, compat = step_info(pos, prefs)
        if t < 3:  # the analysis step must match the simulation exactly
            assert np.array_equal(new_pos, fast.step(pos, prefs))
        d = wrap(new_pos - pos)
        unwrapped += d
        path += np.hypot(d[:, 0], d[:, 1])
        pos = new_pos

        # nbrs/best were found from the positions before this move
        switches += (best != prev_best).sum(axis=1)
        prev_best = best
        led_by += np.bincount(best.ravel(), minlength=N)
        sign_ok += (np.sign(compat) == own_sign).mean(axis=1)

        if (t + 1) % MSD_EVERY == 0:
            msd_traj.append(unwrapped.copy())
        if (t + 1) % LAG_NBR == 0:
            persist_sum += _overlap(p_nbrs, nbrs)
            n_persist += 1
            p_nbrs = nbrs.copy()
        if (t + 1) % W_DISP == 0:
            dx = unwrapped - w_x0
            net = np.hypot(dx[:, 0], dx[:, 1])
            straight_sum += net / np.maximum(path - w_path0, 1e-12)
            rel = dx - dx[w_nbrs].mean(axis=1)
            comove_sum += np.hypot(rel[:, 0], rel[:, 1])
            n_disp += 1
            w_x0, w_path0, w_nbrs = unwrapped.copy(), path.copy(), nbrs.copy()

    # MSD per particle at a set of lags (in steps), averaged over origins
    traj = np.array(msd_traj)                     # (frames, N, 2)
    lags = np.unique(np.logspace(0, np.log10(len(traj) // 2), 20).astype(int))
    msd = np.array([((traj[l:] - traj[:-l]) ** 2).sum(-1).mean(0) for l in lags])
    lag_steps = lags * MSD_EVERY
    fit = (lag_steps >= 20) & (lag_steps <= 500)
    lx = np.log(lag_steps[fit])
    ly = np.log(np.maximum(msd[fit], 1e-20))
    alpha = np.polyfit(lx, ly, 1)[0]              # one slope per particle

    return dict(
        prefs=prefs, final_pos=pos % 1.0,
        step=path / record,
        straight=straight_sum / n_disp,
        comove=comove_sum / n_disp,
        persist=persist_sum / n_persist,
        switches=switches / record * 100,
        alpha=alpha,
        led_by=led_by / record,
        sign_ok=sign_ok / record,
        msd=msd.T, lag_steps=lag_steps,
    )


METRICS = ['step', 'straight', 'comove', 'persist', 'switches', 'alpha',
           'led_by', 'sign_ok']


def sign_pattern(prefs):
    """'+-+' style label per particle, and patterns ordered by # positive."""
    labels = np.array([''.join('+' if v > 0 else '-' for v in p) for p in prefs])
    order = sorted({l for l in labels}, key=lambda s: (s.count('+'), s[::-1]))
    return labels, order


def plots(R, seed0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    prefs = R['prefs']
    labels, order = sign_pattern(prefs)
    npos = (prefs > 0).sum(1)

    # 1. Each measure by sign pattern
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, m in zip(axes.ravel(), METRICS):
        ax.boxplot([R[m][labels == o] for o in order], tick_labels=order,
                   showfliers=False)
        ax.set_title(m)
        ax.grid(alpha=0.3)
    fig.suptitle('Stability measures by preference sign pattern '
                 '(ordered by number of positive dims)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'by_sign_pattern.png'), dpi=110)
    plt.close(fig)

    # 2. Mean MSD curves by number of positive dims
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(K + 1):
        sel = npos == c
        ax.loglog(R['lag_steps'], R['msd'][sel].mean(0), 'o-',
                  label=f'{c} positive (n={sel.sum()})')
    ls = R['lag_steps']
    ref = R['msd'].mean(0)[0]
    ax.loglog(ls, ref * (ls / ls[0]) ** 2, 'k:', lw=1, label='slope 2 (straight)')
    ax.loglog(ls, ref * (ls / ls[0]), 'k--', lw=1, label='slope 1 (random walk)')
    ax.set_xlabel('lag (steps)')
    ax.set_ylabel('mean squared displacement')
    ax.legend()
    ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'msd_by_npos.png'), dpi=110)
    plt.close(fig)

    # 3. Preference cube coloured by measure (2D slices: dim0 vs dim1,
    #    split by sign of dim2), binned means
    show = ['straight', 'comove', 'persist', 'switches']
    fig, axes = plt.subplots(2, len(show), figsize=(5 * len(show), 9))
    for col, m in enumerate(show):
        lo, hi = np.percentile(R[m], [2, 98])
        for row, (name, sel) in enumerate((('dim2 > 0', prefs[:, 2] > 0),
                                           ('dim2 < 0', prefs[:, 2] < 0))):
            ax = axes[row, col]
            hb = ax.hexbin(prefs[sel, 0], prefs[sel, 1], C=R[m][sel],
                           gridsize=14, reduce_C_function=np.mean,
                           vmin=lo, vmax=hi, cmap='viridis')
            ax.set_title(f'{m}  ({name})')
            ax.set_xlabel('pref dim0')
            ax.set_ylabel('pref dim1')
            fig.colorbar(hb, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'pref_space.png'), dpi=110)
    plt.close(fig)

    # 4. Space: one seed's final positions, coloured by prefs and by measures
    s = R['seed_idx'] == 0
    fp = R['final_pos'][s]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8))
    axes[0].scatter(fp[:, 0], fp[:, 1], s=3,
                    c=np.clip((prefs[s] + 1) / 2, 0, 1))
    axes[0].set_title(f'seed {seed0}: preference colour')
    for ax, m in zip(axes[1:], ['straight', 'persist', 'switches']):
        lo, hi = np.percentile(R[m], [2, 98])
        sc = ax.scatter(fp[:, 0], fp[:, 1], s=3, c=R[m][s], vmin=lo, vmax=hi,
                        cmap='viridis')
        ax.set_title(m)
        fig.colorbar(sc, ax=ax)
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_facecolor('black' if ax is axes[0] else 'white')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'space.png'), dpi=110)
    plt.close(fig)

    # 5. How the measures relate to each other
    M = np.array([R[m] for m in METRICS])
    C = np.corrcoef(M)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=45, ha='right')
    ax.set_yticks(range(len(METRICS)), METRICS)
    for i in range(len(METRICS)):
        for j in range(len(METRICS)):
            ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im)
    ax.set_title('Correlation between measures (per particle)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'correlations.png'), dpi=110)
    plt.close(fig)


def summary(R):
    labels, order = sign_pattern(R['prefs'])
    lines = ['pattern      n  ' + ''.join(f'{m:>10}' for m in METRICS)]
    for o in order + ['all']:
        sel = labels == o if o != 'all' else np.ones(len(labels), bool)
        lines.append(f'{o:>7} {sel.sum():6d}  ' +
                     ''.join(f'{np.median(R[m][sel]):10.4f}' for m in METRICS))
    return '\n'.join(lines)


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    burn_in = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    record = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    os.makedirs(OUT, exist_ok=True)

    results = []
    for s in range(n_seeds):
        t0 = time.perf_counter()
        r = run_seed(sim.SEED + s, burn_in, record)
        r['seed_idx'] = np.full(N, s)
        results.append(r)
        print(f'seed {sim.SEED + s}: {time.perf_counter() - t0:.1f}s', flush=True)

    R = {k: np.concatenate([r[k] for r in results])
         for k in results[0] if k != 'lag_steps'}
    R['lag_steps'] = results[0]['lag_steps']
    np.savez(os.path.join(OUT, 'stability.npz'), **R)

    text = (f'{n_seeds} seeds, burn-in {burn_in}, record {record} steps; '
            f'medians per sign pattern\n' + summary(R))
    print(text)
    with open(os.path.join(OUT, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    plots(R, sim.SEED)
    print('plots in', OUT)


if __name__ == '__main__':
    main()
