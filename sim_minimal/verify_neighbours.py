"""
Check that the drawn neighbourhood is the one the simulation uses, at the
default sizes and others.

    python -m sim_minimal.verify_neighbours
"""

import sys

import numpy as np

from scipy.spatial import cKDTree

from . import far, fast, forces, sim, solve
from .neighbours import look


def main():
    ok = True

    def check(name, good, note=''):
        nonlocal ok
        ok &= bool(good)
        print('OK  ' if good else 'FAIL', name, note, flush=True)

    start, prefs = sim.init()
    pos = start
    for _ in range(300):
        pos = fast.step(pos, prefs)
    d, some = 1 / np.sqrt(sim.N), np.random.default_rng(0).choice(sim.N, 150, False)
    angle = forces.start_angles(sim.N)

    def drawn(x, law, **sizes):
        return np.array([look(x, prefs, angle, i, law, **sizes)['pulls'].sum(0) for i in some])

    for rule in solve.RULES:
        for sizes in ({}, dict(n_nbr=5), dict(n_nbr=100), dict(n_nbr=60, within=1.5), dict(within=0.05),
                      dict(weigh='own'), dict(weigh='leader'), dict(weigh='signs')):
            lead, w = solve.links(pos, prefs, rule, **sizes)
            real = solve.move_direct(pos, lead, w, False)[some] / d
            gap = np.abs(real - drawn(pos, 'leader', rule=rule, **sizes)).max(1)
            # the original multiplies values in float32, hence 1e-7; a tie for
            # the last place can go either way, so allow a couple
            check(f'follow the leader, {rule} {sizes or "defaults"}', (gap > 1e-7).sum() <= 2,
                  f'({(gap > 1e-7).sum()} of {len(some)} differ, median {np.median(gap):.0e})')
    for start_at in (start, pos):
        near = cKDTree(start_at % 1.0, boxsize=1.0).query(start_at % 1.0, k=22)[1]
        crowd = prefs.astype(float)[near].sum(1) / 22
        gap = np.abs(far.voices(start_at, prefs) - crowd).max(1)
        check('crowd voices', (gap > 1e-12).sum() <= 4, f'({(gap > 1e-12).sum()} differ: ties)')
    for rule in ('highest', 'loudest'):
        for weigh in solve.WEIGHS:
            for voice, kind in ((far.voices(pos, prefs), 'crowd'), (far.voices(pos, prefs, False), 'own')):
                for sizes in (dict(strength=0.1, reach=8.0, apart=3.0), dict(strength=1.0, reach=20.0, apart=0.0)):
                    lead, w = solve.links(pos, prefs, rule, weigh=weigh)
                    real = (solve.move_direct(pos, lead, w, False)
                            + far.move(pos, voice, rule == 'loudest', weigh, **sizes))[some] / d
                    gap = np.abs(real - drawn(pos, 'leader', rule=rule, weigh=weigh,
                                              far=dict(voice=voice, **sizes))).max(1)
                    check(f'far leaders, {rule}, {weigh}, {kind} voice, reach {sizes["reach"]:.0f}',
                          (gap > 1e-7).sum() <= 2, f'({(gap > 1e-7).sum()} of {len(some)} differ)')
    a = far.step(pos, prefs, strength=0.0, rule='loudest') - solve.step(pos, prefs, 'loudest')
    check('strength 0 changes nothing', np.abs(a - np.round(a)).max() < 1e-15)

    new = solve.step(pos, prefs, n_nbr=20)
    check('changing the count changes the motion', not np.array_equal(new, fast.step(pos, prefs)))
    a, b = pos, pos
    for _ in range(50):
        a, b = solve.step(a, prefs, n_nbr=21, within=solve.NO_LIMIT), fast.step(b, prefs)
    check('21 nearest and no limit is the original, bit for bit', np.array_equal(a, b))

    # The most different softness settings must meet the rules they stand between
    a = [forces.moves(pos, prefs, angle, 'gravity', average=True, softness=s, reach=2.6)[0]
         for s in (1e9, forces.EVERYONE, 0.0, forces.HARD)]
    check('very soft is everyone', np.abs(a[0] - a[1]).max() < 1e-8)
    clear = []                                   # leaders well ahead of the runners-up
    for i in range(sim.N):
        ids = look(pos, prefs, angle, i, 'gravity', reach=2.6)['ids']
        top = np.sort(prefs[ids], axis=0)[-2:]
        clear.append(len(top) == 2 and (top[1] - top[0]).min() > 12 * forces.HARD)
    gap = np.abs(a[2] - a[3])[clear].max()
    check('hardly soft is one leader, where the leaders are clear', gap < 0.01,
          f'(max diff {gap:.0e} spacings, {sum(clear)} particles)')

    for law in forces.LAWS:
        x = start
        for _ in range(200):
            x, _ = forces.step(x, prefs, angle, law)
        for sizes in ({}, dict(n_far=60, bond_reach=1.2) if law == 'bonds' else dict(reach=2.0),
                      dict(n_far=3) if law == 'bonds' else dict(reach=20.0),
                      *([dict(average=True), dict(average=True, reach=3.0),
                         *(dict(average=a, softness=s, reach=r) for a in (False, True)
                           for s, r in ((0.0, 8.0), (0.0, 0.7), (0.01, 8.0), (0.3, 2.6), (1e6, 8.0)))]
                        if law in ('electric', 'gravity') else [])):
            real = forces.moves(x, prefs, angle, law, **sizes)[0][some]
            gap = np.abs(real - drawn(x, law, **sizes)).max()
            check(f'{law} {sizes or "defaults"}', gap < 1e-9, f'(max diff {gap:.0e})')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
