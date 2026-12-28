"""
What one particle sees and feels under the current law, for drawing.

Written out plainly in NumPy, separately from the fast code, so that
verify_neighbours.py can check one against the other. Distances are in
particle spacings (1 / sqrt(N)).
"""

import numpy as np

from . import forces, solve
from .far import DIGITS, TOGETHER
from .sim import N_NBR, STEP_SIZE


def look(pos, prefs, angle, i, law, rule='highest', tau=solve.TAU, n_nbr=N_NBR,
         within=solve.NO_LIMIT, pull=forces.PULL, room=forces.ROOM, reach=forces.REACH,
         bond_reach=forces.BOND_REACH, n_far=forces.N_FAR, h=STEP_SIZE,
         average=False, softness=forces.EVERYONE, weigh='both',
         far=None):
    """Returns a dict:
        ids      the particles i sees, nearest first
        offsets  where they are, from i
        pulls    the move each one asks of i ((0, 0) if i ignores it)
        circles  radii of the neighbourhood's edges
    far: for law 'leader', dict(voice=..., strength, reach, apart) as in far.py;
    its leaders come last in ids, and its reach last in circles.
    law 'leader' is the original simulation, with step size h. Mutual pulls and the solved step
    act after this and are not included."""
    n, d = len(pos), 1 / np.sqrt(len(pos))
    p = prefs.astype(np.float64)
    off = pos - pos[i]
    off = (off - np.round(off)) / d
    dist = np.sqrt((off ** 2).sum(1))
    order = np.argsort(dist, kind='stable')
    order = order[order != i]

    if law == 'leader':
        ids = order[:n_nbr]
        ids = ids[dist[ids] <= within]
        circles = [within if len(ids) < min(n_nbr, n - 1) else dist[ids[-1]]]
        w = np.zeros(len(ids))
        for k in range(p.shape[1] if len(ids) else 0):
            v = p[ids, k]
            mine = p[i, k] if weigh in ('both', 'own') else np.sign(p[i, k])
            say = v if weigh in ('both', 'leader') else np.sign(v)
            if rule == 'softmax':
                e = np.exp((v - v.max()) / tau)
                w += e / e.sum() * mine * say
            elif rule == 'bestworst':
                for lead in (p[i, k] * v).argmax(), (p[i, k] * v).argmin():
                    w[lead] += mine * say[lead]
            else:
                lead = (np.abs(v) if rule == 'loudest' else v).argmax()
                w[lead] += mine * say[lead]
        w *= h / d
        if far:
            v, away = far['voice'], []
            heard = order[dist[order] <= far['reach']]
            for k in range(p.shape[1] if len(heard) else 0):
                loud = np.abs(v[heard, k]) if rule == 'loudest' else v[heard, k]
                j = heard[np.round(loud, DIGITS).argmax()]
                mine = v[i, k] if weigh in ('both', 'own') else np.sign(v[i, k])
                say = v[j, k] if weigh in ('both', 'leader') else np.sign(v[j, k])
                pull = far['strength'] * h / d * mine * say * (dist[j] > TOGETHER)
                away.append((j, -abs(pull) if dist[j] < far['apart'] else pull))
            ids = np.append(ids, [j for j, _ in away]).astype(int)
            w = np.append(w, [f for _, f in away])
            circles.append(far['reach'])
    elif law == 'bonds':
        near = order[dist[order] < bond_reach]
        far = order[len(near):len(near) + n_far]
        ids = np.concatenate([near, far])
        circles = [bond_reach] + ([dist[far[-1]]] if len(far) else [])
        size = np.linalg.norm(p, axis=1)
        w = np.zeros(len(ids))
        alike = p[near] @ p[i] > forces.ALIKE * size[near] * size[i]
        w[:len(near)] = forces.BOND_PULL * (dist[near] - room) * (alike & (dist[near] > room))
        for k in range(p.shape[1] if len(far) else 0):
            lead = p[far, k].argmax()
            w[len(near) + lead] += 5 * pull * p[i, k] * p[far[lead], k]
    else:
        ids = order[dist[order] <= reach]
        circles = [reach]
        near = np.maximum(dist[ids], max(room, 0.1))
        if law == 'magnet':
            u = off[ids] / np.maximum(dist[ids], 1e-6)[:, None]
            mi, m = (np.stack([np.cos(a), np.sin(a)], -1) for a in (angle[i], angle[ids]))
            s = 0.5 + 0.5 * np.abs(p[:, 0])
            ai, aj = u @ mi, (u * m).sum(1)
            f = -3 * pull * forces.MAGNET * s[i] * s[ids] / near ** 4
            v = aj[:, None] * mi + ai[:, None] * m + (m @ mi - 5 * ai * aj)[:, None] * u
            return dict(ids=ids, offsets=off[ids], pulls=f[:, None] * v, circles=circles)
        heard = np.ones((len(ids), p.shape[1]))
        if softness < forces.HARD and len(ids):
            heard = (np.arange(len(ids))[:, None] == p[ids].argmax(0)).astype(float)
        elif softness < forces.EVERYONE and len(ids):
            heard = np.exp((p[ids] - p[ids].max(0)) / softness)
        w = pull * ((heard * p[ids]) @ p[i]) * (1 if law == 'gravity' else -1)
        w = w * forces.AVERAGE / max(np.abs(w / pull).sum(), 1e-12) if average else w / near ** 2
    pulls = w[:, None] * off[ids] / np.maximum(dist[ids], 1e-12)[:, None]
    return dict(ids=ids, offsets=off[ids], pulls=pulls, circles=circles)
