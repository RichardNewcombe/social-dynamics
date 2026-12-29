"""
Far hearing with a memory: like far.py, but instead of people as they are now,
everyone follows the traces people have left.

Each step everyone leaves its values where it stands, and all traces fade, to
1/e in `lasts` steps. The voice of a place is

    sum of the traces there / (how many they are + one person's worth)

so it says what those who were there stood for, and goes quiet as they fade.
For each preference a particle follows the loudest (or highest) place between
`apart` and `reach` away, responding with its crowd's voice or its own. From
people closer than `apart` right now it keeps clear, as in far.py.

With skip, it ignores places it has been itself (in the last 3 x lasts steps).
Without that, a group ends up following its own trail. Lengths are in particle
spacings.
"""

import numpy as np
from scipy import fft
from numba import njit, prange

from . import far, forces, solve
from .sim import N_NBR, STEP_SIZE

STRENGTH = 0.3
LASTS = 1000
BLUR = 0.7           # how blurred a trace is (standard deviation)
CELLS = 2            # grid cells per spacing, or a few more
OUT = 2.0            # nearest a followed place can be, whatever `apart` is
BEEN = 1.5           # this close to where it was counts as having been there
NEVER = -1e9
SAMPLES = 60         # remembered positions, spread over 3 x lasts


@njit(fastmath=True, inline='always')
def _most(line, off):
    top = NEVER
    for b in range(len(line)):
        top = max(top, line[b] + off[b])
    return top


@njit(parallel=True, cache=True)
def _follow(x, y, voice, places, past, near, reach, been, weigh, loudest):
    """Sum of the responses (N, 2) to the best place for each preference, and
    those places: offsets (N, K, 2) and voices (N, K; 0 if there is none).
    places: (K, M, M), by x and y cell. past: (S, N, 2)."""
    n, k_dims, m = len(x), len(places), places.shape[1]
    r = min(int(reach * m) + 1, (m - 1) // 2)
    move, to, heard = np.zeros((n, 2)), np.zeros((n, k_dims, 2)), np.zeros((n, k_dims))
    # padded, so that no index wraps round
    wide = np.empty((k_dims, m + 2 * r, m + 2 * r))
    loud = np.empty_like(wide)
    for k in range(k_dims):
        for a in range(m + 2 * r):
            for b in range(m + 2 * r):
                v = places[k, (a - r) % m, (b - r) % m]
                wide[k, a, b], loud[k, a, b] = v, abs(v) if loudest else v
    for block in prange((n + 15) // 16):
        skip = np.empty((2 * r + 1, 2 * r + 1))       # 0, or NEVER to rule a place out
        for i in range(16 * block, min(n, 16 * block + 16)):
            cx, cy = int(x[i] * m), int(y[i] * m)
            fx, fy = (cx + 0.5) / m - x[i], (cy + 0.5) / m - y[i]     # to my cell's centre
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    d2 = (a / m + fx) ** 2 + (b / m + fy) ** 2
                    skip[a + r, b + r] = NEVER if d2 < near * near or d2 > reach * reach else 0.0
            w = int(been * m) + 1
            for s in range(len(past)):
                px, py = past[s, i, 0] - x[i], past[s, i, 1] - y[i]
                px, py = px - np.round(px), py - np.round(py)
                if px * px + py * py < max(near - been, 0.0) ** 2 or max(abs(px), abs(py)) > reach + been:
                    continue                 # all of it is ruled out already
                pa, pb = int(np.floor((px - fx) * m + 0.5)), int(np.floor((py - fy) * m + 0.5))
                for a in range(max(pa - w, -r), min(pa + w, r) + 1):
                    for b in range(max(pb - w, -r), min(pb + w, r) + 1):
                        if (a / m + fx - px) ** 2 + (b / m + fy - py) ** 2 <= been * been:
                            skip[a + r, b + r] = NEVER
            for k in range(k_dims):
                top, ta, tb = NEVER / 2, -1, 0
                for a in range(2 * r + 1):
                    v = _most(loud[k, cx + a, cy:cy + 2 * r + 1], skip[a])
                    if v > top:
                        top, ta = v, a
                if ta < 0:
                    continue
                while loud[k, cx + ta, cy + tb] + skip[ta, tb] != top:
                    tb += 1
                dx, dy = (ta - r) / m + fx, (tb - r) / m + fy
                v = wide[k, cx + ta, cy + tb]
                f = solve._respond(voice[i, k], v, weigh) / np.sqrt(dx * dx + dy * dy)
                move[i, 0] += f * dx
                move[i, 1] += f * dy
                to[i, k, 0], to[i, k, 1], heard[i, k] = dx, dy, v
    return move, to, heard


class Traces:
    """The traces left so far, and where everyone has been."""

    def __init__(self, prefs):
        n = len(prefs)
        self.m = fft.next_fast_len(CELLS * int(np.ceil(np.sqrt(n))), real=True)
        self.left = np.concatenate([prefs.astype(np.float64).T, np.ones((1, n))])
        self.field = np.zeros((len(self.left), self.m, self.m))
        self.d = 1 / np.sqrt(n)
        k = 2 * np.pi * np.fft.fftfreq(self.m, 1 / self.m)
        k2 = k[:, None] ** 2 + k[:self.m // 2 + 1] ** 2
        self.blur = np.exp(-k2 * (BLUR * self.d) ** 2 / 2)
        self.one = 1 / (2 * np.pi * (BLUR * self.d * self.m) ** 2)   # one person's, at its middle
        self.past, self.steps = [], 0

    def leave(self, pos, lasts=LASTS):
        """Fade, and add everyone where they stand now."""
        q = forces._wrapped(pos)
        cell = (q[:, 0] * self.m).astype(int) * self.m + (q[:, 1] * self.m).astype(int)
        a = 1 / max(lasts, 1)
        self.field *= 1 - a
        for f, w in zip(self.field, self.left):
            f += a * np.bincount(cell, w, self.m ** 2).reshape(self.m, self.m)
        if self.steps % max(1, round(3 * lasts / SAMPLES)) == 0:
            self.past.append((self.steps, q))
        self.past = [p for p in self.past if p[0] > self.steps - 3 * lasts][-2 * SAMPLES:]
        self.steps += 1

    def places(self):
        """Voice of every place (K, M, M), and how much is there, 0 to 1."""
        f = fft.irfft2(fft.rfft2(self.field, workers=-1) * self.blur, s=(self.m, self.m), workers=-1)
        many = np.maximum(f[-1], 0)
        return f[:-1] / (many + self.one), many / (many + self.one)

    def follow(self, pos, voice, loudest=False, weigh='both', reach=far.REACH, apart=far.APART,
               skip=True, who=slice(None)):
        """See _follow; lengths come back as fractions of the square. who: only
        for these."""
        q = forces._wrapped(pos)[who]
        past = np.array([p[who] for _, p in self.past]) if skip and self.past else np.zeros((0, len(q), 2))
        return _follow(q[:, 0], q[:, 1], voice[who], self.places()[0], past, max(apart, OUT) * self.d,
                       float(reach) * self.d, BEEN * self.d, solve.WEIGHS.index(weigh), loudest)

    def look(self, seen, pos, i, voice, strength=STRENGTH, h=STEP_SIZE, weigh='both',
             reach=far.REACH, **who):
        """Add the places i follows to what it sees (see neighbours.look), as if
        a copy of i stood at each."""
        _, to, heard = self.follow(pos, voice, weigh=weigh, reach=reach, who=[i], **who)
        to, heard = to[0] / self.d, heard[0]
        mine = voice[i] if weigh in ('both', 'own') else np.sign(voice[i])
        say = heard if weigh in ('both', 'leader') else np.sign(heard)
        size = strength * h / self.d * mine * say / np.maximum(np.linalg.norm(to, axis=1), 1e-9)
        return dict(ids=np.append(seen['ids'], np.full(len(to), i)),
                    offsets=np.concatenate([seen['offsets'], to]),
                    pulls=np.concatenate([seen['pulls'], size[:, None] * to]),
                    circles=[*seen['circles'], reach])

    def picture(self):
        """The traces as colours (M, M, 3), rows from the bottom up: hue for what
        was stood for, black where nobody has been."""
        voice, much = self.places()
        c = np.clip(0.5 + 0.8 * voice[:3], 0.05, 1) * much ** 0.3
        return np.ascontiguousarray(c.transpose(2, 1, 0)).astype(np.float32)

    def step(self, pos, prefs, crowd=True, strength=STRENGTH, reach=far.REACH, apart=far.APART,
             lasts=LASTS, skip=True, h=STEP_SIZE, **near):
        """One step of solve.step (options in near), plus the traces."""
        self.leave(pos, lasts)
        loudest, weigh = near.get('rule') == 'loudest', near.get('weigh', 'both')
        voice = far.voices(pos, prefs, crowd, near.get('n_nbr', N_NBR), near.get('within', solve.NO_LIMIT))
        move = strength * h * self.follow(pos, voice, loudest, weigh, reach, apart, skip)[0]
        if apart > far.TOGETHER:                 # keep clear of those too close now
            move += far.move(pos, voice, loudest, weigh, strength, apart, apart, h)
        return (solve.step(pos, prefs, h=h, **near) + move) % 1.0
