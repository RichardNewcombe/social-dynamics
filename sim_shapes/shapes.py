"""Target shapes. Each returns (N, 2 or 3) points in [-1, 1]; a particle's
preference vector IS its point, so the shape is written into the preferences."""

import numpy as np


def _ring(rng, n, r0, r1, a0=0.0, a1=2 * np.pi):
    a, r = rng.uniform(a0, a1, n), rng.uniform(r0, r1, n)
    return np.c_[r * np.cos(a), r * np.sin(a)]


def _disc(rng, n, cx, cy, radius):
    a, r = rng.uniform(0, 2 * np.pi, n), radius * np.sqrt(rng.random(n))
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def smiley(rng, n, word):
    eye, mouth = n // 8, n // 4
    return np.concatenate([
        _ring(rng, n - 2 * eye - mouth, 0.94, 1.0),
        _disc(rng, eye, -0.35, 0.3, 0.13), _disc(rng, eye, 0.35, 0.3, 0.13),
        _ring(rng, mouth, 0.56, 0.63, 1.15 * np.pi, 1.85 * np.pi)])


def circle(rng, n, word):
    return _ring(rng, n, 0.97, 1.0)


def square(rng, n, word):
    t, side = rng.uniform(-0.9, 0.9, n), rng.integers(0, 4, n)
    edge = np.where(side % 2, 0.9, -0.9)
    return np.where((side < 2)[:, None], np.c_[t, edge], np.c_[edge, t])


def text(rng, n, word):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=80)
    x0, y0, x1, y1 = font.getbbox(word)
    img = Image.new('L', (int(x1 - x0) + 4, int(y1 - y0) + 4))
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), word, fill=255, font=font)
    ys, xs = np.nonzero(np.array(img) > 128)
    if len(xs) == 0:
        raise ValueError(f"nothing to draw for the word {word!r}")
    pick = rng.integers(0, len(xs), n)
    p = np.c_[xs[pick], -ys[pick]] + rng.random((n, 2))
    p -= (p.max(0) + p.min(0)) / 2
    return p / np.abs(p).max()


def knot(rng, n, word):
    t = rng.uniform(0, 2 * np.pi, n)
    return np.c_[np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t),
                 -np.sin(3 * t)] / 3


def random3(rng, n, word):
    """No shape: uniform random preferences, as in sim_minimal."""
    return rng.uniform(-1, 1, (n, 3))


SHAPES = {'smiley': smiley, 'circle': circle, 'square': square, 'word': text,
          'knot': knot, 'random': random3}


def make(name, n, rng, word='HELLO'):
    return SHAPES[name](rng, n, word)
