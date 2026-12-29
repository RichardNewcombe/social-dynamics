"""
Check traces.py against the same rule written out plainly.

    python -m sim_minimal.verify_traces
"""

import sys

import numpy as np

from . import far, sim, solve
from .traces import BEEN, BLUR, OUT, Traces


def main():
    ok = True

    def check(name, good, note=''):
        nonlocal ok
        ok &= bool(good)
        print('OK  ' if good else 'FAIL', name, note, flush=True)

    lasts, n = 200, sim.N
    pos, prefs = sim.init()
    p, d, some = prefs.astype(float), 1 / np.sqrt(n), np.random.default_rng(0).choice(n, 60, False)
    t, track = Traces(prefs), []
    for s in range(400):
        track.append(pos % 1.0)
        pos = t.step(pos, prefs, lasts=lasts, rule='loudest')
    m, at = t.m, (np.arange(t.m) + 0.5) / t.m

    # The voice of some places, adding up every trace one by one
    rng, gap = np.random.default_rng(1), 0.0
    voice, _ = t.places()
    for a, b in rng.integers(0, m, (40, 2)):
        total = np.zeros(4)
        for s, x in enumerate(track):
            cell = (np.floor(x * m) + 0.5) / m
            v = cell - [at[a], at[b]]
            v -= np.round(v)
            w = np.exp(-(v ** 2).sum(1) / (2 * (BLUR * d) ** 2)) * (1 - 1 / lasts) ** (len(track) - 1 - s) / lasts
            total += w @ np.c_[p, np.ones(n)]
        gap = max(gap, np.abs(total[:3] / (total[3] + 1) - voice[:, a, b]).max())
    check('voices of places', gap < 1e-4, f'(max diff {gap:.0e}; the blur is cut off at the grid)')

    grid = np.stack(np.meshgrid(at, at, indexing='ij'), -1)
    crowd = far.voices(pos, prefs)
    for loudest in (False, True):
        for weigh in solve.WEIGHS:
            for reach, apart, skip in ((8.0, 3.0, True), (8.0, 3.0, False), (12.0, 0.0, True)):
                move, _, _ = t.follow(pos, crowd, loudest, weigh, reach, apart, skip)
                gap = 0.0
                for i in some:
                    v = grid - pos[i]
                    v -= np.round(v)
                    r = np.sqrt((v ** 2).sum(-1)) / d
                    out = (r < max(apart, OUT)) | (r > reach)
                    for _, q in t.past if skip else ():
                        u = grid - q[i]
                        u -= np.round(u)
                        out |= np.sqrt((u ** 2).sum(-1)) <= BEEN * d
                    want = np.zeros(2)
                    for k in range(3):
                        loud = np.where(out, -np.inf, np.abs(voice[k]) if loudest else voice[k])
                        j = np.unravel_index(loud.argmax(), loud.shape)
                        if loud[j] == -np.inf:
                            continue
                        mine = crowd[i, k] if weigh in ('both', 'own') else np.sign(crowd[i, k])
                        say = voice[k][j] if weigh in ('both', 'leader') else np.sign(voice[k][j])
                        want += mine * say * v[j] / np.linalg.norm(v[j])
                    gap = max(gap, np.abs(want - move[i]).max())
                check(f'{"loudest" if loudest else "highest"}, {weigh}, reach {reach:.0f}, apart {apart:.0f}, '
                      f'{"skipping" if skip else "keeping"} places it has been', gap < 1e-9, f'(max diff {gap:.0e})')
    from .neighbours import look
    who, gap = dict(strength=0.3, h=sim.STEP_SIZE), 0.0
    new = t.follow(pos, crowd, True)[0] * 0.3 * sim.STEP_SIZE + far.move(pos, crowd, True, strength=0.3, reach=3.0)
    for i in some:
        near = look(pos, prefs, None, i, 'leader', 'loudest', far=dict(voice=crowd, strength=0.0, reach=3.0, apart=3.0))
        with_ = look(pos, prefs, None, i, 'leader', 'loudest', far=dict(voice=crowd, strength=0.3, reach=3.0, apart=3.0))
        seen = t.look(with_, pos, i, crowd, loudest=True, **who)
        gap = max(gap, np.abs(seen['pulls'].sum(0) - near['pulls'].sum(0) - new[i] / d).max())
    check('what is drawn is what moves them', gap < 1e-9, f'(max diff {gap:.0e})')
    a = Traces(prefs).step(pos, prefs, strength=0.0, rule='loudest') - solve.step(pos, prefs, 'loudest')
    check('strength 0 changes nothing', np.abs(a - np.round(a)).max() < 1e-15)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
