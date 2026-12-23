"""
Shape builder: particles whose preferences ARE a shape (see core.py).

    python -m sim_shapes                    smiley, 21 nearest neighbours
    python -m sim_shapes --word RICHARD     spell something
    python -m sim_shapes --shape knot --particles 4000 --seed 3
    python -m sim_shapes --rings            start with the trained rings

Left: the particles in space. Right: the target, i.e. the preferences
themselves. A particle has the same colour in both, so a complete copy on the
left shows the same colours in the same places as the right.

G switches to the trained rings (sim_rings): the minimal pull/push rule with
fixed, trained preference values. There the right side is only where each
particle belongs; the particles know neither that nor any distance.

Everything is in the clickable panel. Shortcuts:
  G     program: shape builder <-> trained rings
  Space pause, R restart, X scatter a third, Q/Esc quit, H hide the panel
  1-6   shape: smiley, circle, square, word, knot, random
  N     partners: nearest -> most similar met so far -> random pairs
  [ ]   number of nearest neighbours down / up
  S     strangers per step: 0 -> 1 -> 2 -> 4 -> 0
  L     lengths: from preferences -> two for everyone -> one for everyone
  D     world: flat (2D) <-> solid (3D)
  C     colour by preference <-> by copy of the shape
  Up/Down  steps per drawn frame
With the rings: 1-6 set of values, [ ] fewer / more copies, S strangers,
  M copies start separate <-> mixed, L one leader <-> softmax
Drag to rotate a 3D view, scroll to zoom the left view.
"""

import argparse
import time

import numpy as np

from sim_minimal.panel import COLUMN, Panel, glfw   # first: sets up the GLFW library
import moderngl

from sim_minimal.__main__ import VERT_3D, DOT_FRAG, LINE_FRAG, axes_geometry, camera
from . import shapes
from .core import World, PARTNERS, LENGTHS
from sim_rings.world import RingWorld, RINGS, RULES, MAX_COPIES

POINT = VERT_3D.replace('gl_PointSize = 6.0;', 'gl_PointSize = size;').replace(
    'uniform mat4 mvp;', 'uniform mat4 mvp;\nuniform float size;')
assert 'gl_PointSize = size' in POINT
NEIGHBOURS = (1, 2, 3, 4, 6, 10, 15, 21, 30, 40, 60, 80, 120, 160, 200)
STRANGERS = (0, 1, 2, 4)
MOST = 2000            # neighbours at most, to keep huge worlds from running out of memory
NAMES = list(shapes.SHAPES)
RING_NAMES = list(RINGS)
MEASURE_EVERY = 0.5    # seconds between fits of the target (a few ms each)


def pad3(p):
    """(N, 2 or 3) -> (N, 3) float32."""
    return np.c_[p, np.zeros((len(p), 3 - p.shape[1]))].astype('f4')


def pref_colours(prefs):
    c = (prefs[:, :3] + 1) / 2
    if c.shape[1] == 2:                 # blue makes up for a missing third
        c = np.c_[c, 0.9 - 0.5 * c[:, 0]]
    return np.clip(c, 0, 1).astype('f4')


def copy_colours(labels):
    """A distinct hue per copy, grey for particles that fit none."""
    h = (labels * 0.618034) % 1.0
    c = np.clip(np.abs((h[:, None] * 6 + np.array([0, 4, 2])) % 6 - 3) - 1, 0, 1)
    c = 0.25 + 0.75 * c
    c[labels < 0] = 0.3
    return c.astype('f4')


def flat(half, aspect):
    """Look straight at the xy plane, `half` units from centre to edge."""
    m = np.diag([1 / (half * max(aspect, 1)), 1 / (half * max(1 / aspect, 1)), 0, 1])
    return m.astype('f4')


def main():
    ap = argparse.ArgumentParser(prog='python -m sim_shapes')
    ap.add_argument('--shape', choices=NAMES)
    ap.add_argument('--word', help='text to spell (implies --shape word)')
    ap.add_argument('--particles', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rings', action='store_true', help='start with the trained rings')
    args = ap.parse_args()
    if args.particles < 300:
        ap.error('--particles must be at least 300')

    st = dict(shape=args.shape or ('word' if args.word else 'smiley'),
              word=args.word or 'HELLO', running=True, every=1, restart=False,
              rebuild=False, scatter=False, by_copy=False, rotate=True, panel=True,
              yaw=np.radians(35), pitch=np.radians(20), zoom=1.0, drag=None, note='',
              new_view=False)

    def target():
        rng = np.random.default_rng(args.seed)
        return shapes.make(st['shape'], args.particles, rng, st['word'])

    builder, rings = World(target(), seed=args.seed), RingWorld(seed=args.seed)
    world = rings if args.rings else builder
    every = {id(builder): 1, id(rings): 10}        # the rings take small steps
    st['every'] = every[id(world)]

    def switch():
        nonlocal world
        every[id(world)] = st['every']
        world = builder if world is rings else rings
        st.update(every=every[id(world)], zoom=1.0, new_view=True, note='')

    def set_rings(name=None, copies=None, separate=None):
        rings.n_copies = copies or rings.n_copies
        rings.separate = rings.separate if separate is None else separate
        rings.load(name) if name else rings.reset()
        st['new_view'] = True

    if not glfw.init():
        raise RuntimeError('Failed to initialize GLFW')
    h = 700
    if glfw.get_monitors():
        screen = glfw.get_video_mode(glfw.get_primary_monitor()).size
        h = min(screen.height - 130, (screen.width - 20 - COLUMN) // 2)
    for hint, value in ((glfw.CONTEXT_VERSION_MAJOR, 4), (glfw.CONTEXT_VERSION_MINOR, 1),
                        (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                        (glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE), (glfw.DEPTH_BITS, 24)):
        glfw.window_hint(hint, value)
    window = glfw.create_window(COLUMN + 2 * h, h, 'sim_shapes', None, None)
    if not window:
        raise RuntimeError('Failed to create the window')
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    ctx = moderngl.create_context(require=410)

    n = max(args.particles, MAX_COPIES * 200)      # room for the largest ring set
    buf_pos, buf_col, buf_pref, buf_prefcol = (ctx.buffer(reserve=n * 12) for _ in range(4))
    points = ctx.program(vertex_shader=POINT, fragment_shader=DOT_FRAG)
    lines = ctx.program(vertex_shader=VERT_3D, fragment_shader=LINE_FRAG)
    vao_space = ctx.vertex_array(points, [(buf_pos, '3f', 'in_p'), (buf_col, '3f', 'in_color')])
    vao_pref = ctx.vertex_array(points, [(buf_pref, '3f', 'in_p'), (buf_prefcol, '3f', 'in_color')])
    ax_v, ax_c = axes_geometry()
    vao_axes = ctx.vertex_array(lines, [(ctx.buffer(ax_v.tobytes()), '3f', 'in_p'),
                                        (ctx.buffer(ax_c.tobytes()), '3f', 'in_color')])

    def cycle(options, value, by=1, wrap=True):
        i = options.index(value) + by
        return options[i % len(options) if wrap else min(max(i, 0), len(options) - 1)]

    def set_dim(dim):
        if dim != world.dim:
            world.reset(dim=dim)
            st['zoom'], st['fresh'] = 1.0, True

    def on_key(win, key, scancode, action, mods):
        if panel.wants_keyboard() or action == glfw.RELEASE:
            return
        if key == glfw.KEY_UP:
            st['every'] = min(st['every'] + 1, 50)
        elif key == glfw.KEY_DOWN:
            st['every'] = max(st['every'] - 1, 1)
        elif world is rings and key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
            by = 1 if key == glfw.KEY_RIGHT_BRACKET else -1
            set_rings(copies=int(np.clip(rings.n_copies + by, 1, MAX_COPIES)))
        elif key == glfw.KEY_LEFT_BRACKET:
            world.n_nbr = max([k for k in NEIGHBOURS if k < world.n_nbr], default=NEIGHBOURS[0])
        elif key == glfw.KEY_RIGHT_BRACKET:
            world.n_nbr = min([k for k in NEIGHBOURS if k > world.n_nbr], default=world.n_nbr)
        elif action != glfw.PRESS:
            return
        elif key == glfw.KEY_SPACE:
            st['running'] = not st['running']
        elif key == glfw.KEY_R:
            st['restart'] = True
        elif key == glfw.KEY_X:
            st['scatter'] = True
        elif key == glfw.KEY_H:
            st['panel'] = not st['panel']
        elif key == glfw.KEY_G:
            switch()
        elif key == glfw.KEY_S:
            world.strangers = min([s for s in STRANGERS if s > world.strangers], default=0)
        elif key == glfw.KEY_C:
            st['by_copy'], st['fresh'] = not st['by_copy'], True
        elif key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            glfw.set_window_should_close(win, True)
        elif world is rings:                       # the rest differs per program
            if key == glfw.KEY_M:
                set_rings(separate=not rings.separate)
            elif key == glfw.KEY_L:
                rings.rule = cycle(RULES, rings.rule)
            elif glfw.KEY_1 <= key < glfw.KEY_1 + len(RING_NAMES):
                set_rings(RING_NAMES[key - glfw.KEY_1])
        elif key == glfw.KEY_N:
            world.partners = cycle(PARTNERS, world.partners)
        elif key == glfw.KEY_L:
            world.length = cycle(LENGTHS, world.length)
        elif key == glfw.KEY_D:
            set_dim(5 - world.dim)
        elif glfw.KEY_1 <= key < glfw.KEY_1 + len(NAMES):
            st['shape'], st['rebuild'] = NAMES[key - glfw.KEY_1], True

    def on_button(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            x, y = glfw.get_cursor_pos(win)
            width, column = glfw.get_window_size(win)[0], COLUMN if st['panel'] else 0
            solid = world.dim == 3 or x > (width + column) / 2
            press = action == glfw.PRESS and not panel.wants_mouse()
            st['drag'] = (x, y) if press and solid else None

    def on_cursor(win, x, y):
        if st['drag'] is not None:
            x0, y0 = st['drag']
            st['yaw'] += (x - x0) * 0.01
            st['pitch'] = float(np.clip(st['pitch'] + (y - y0) * 0.01, -1.5, 1.5))
            st['drag'] = (x, y)

    def on_scroll(win, dx, dy):
        if not panel.wants_mouse():
            st['zoom'] = float(np.clip(st['zoom'] * 1.1 ** dy, 0.2, 20))

    glfw.set_key_callback(window, on_key)
    glfw.set_mouse_button_callback(window, on_button)
    glfw.set_cursor_pos_callback(window, on_cursor)
    glfw.set_scroll_callback(window, on_scroll)
    panel = Panel(window)

    def shape_settings():
        panel.heading('Shape')
        for i, name in enumerate(NAMES):
            if panel.button(f'{name} [{i + 1}]##shape', '', i % 3 > 0):
                st['shape'], st['rebuild'] = name, True
        word, entered = panel.text_input('word', st['word'], 'Type, then press Enter')
        if entered and word.strip():
            st.update(word=word.strip(), shape='word', rebuild=True)
        panel.heading('Partners  [N]')
        world.partners = panel.choice(
            {'nearest': 'nearest in space', 'similar': 'most similar met so far',
             'pairs': 'random pairs, one at a time'}, world.partners,
            {'nearest': 'Whoever is closest right now', 'similar': 'Remember the particles most '
             'like me; meet the 8 nearest and any strangers',
             'pairs': 'The simplest version: move two random particles to the right '
             'distance, repeat. No solver, no neighbours'})
        if world.partners == 'pairs':
            world.n_pairs = panel.slider('pairs per step', world.n_pairs, 1, 50000,
                                         'How many pairs move, one after another', True)
        else:
            if world.partners == 'nearest':
                world.n_nbr = panel.slider('neighbours  [ ]', world.n_nbr, 1,
                                           min(len(world.pos) - 1, MOST), 'How many', True)
            else:
                world.keep = panel.slider('similar partners', world.keep, 0, 12,
                                          'How many to remember. 0 leaves only the strangers')
            world.strangers = panel.slider('strangers  [S]', world.strangers, 0, 8, 'Random '
                                           'particles each one meets per step, at any distance')
        panel.heading('Distance to partners  [L]')
        world.length = panel.choice(
            {'preference': 'from preferences', 'two': 'two lengths for everyone',
             'shared': 'one length for everyone'}, world.length,
            {'preference': 'As far apart as our preferences differ',
             'two': 'Near if compatible, far if not',
             'shared': 'Compatible particles share one spacing, others push apart. '
                       'No distances in the preferences at all'})
        panel.heading('World')
        set_dim(3 if panel.checkbox('solid world (3D)  [D]', world.dim == 3, 'Restarts') else 2)

    def ring_settings():
        panel.heading('Trained values')
        name = panel.choice(RINGS, rings.name, {
            'build_22_21_3': 'The smallest that works. Same values for every random start',
            'build_22_21_6': 'Rounder rings',
            'build_30_21_6': 'Nobody sees everyone, yet it forms a ring that holds its size',
            'build_30_21_12': 'The same with more preferences', 'build_60_45_12': 'Each particle sees 45 others',
            'hold_200_21_12': 'Starts jumbled, not random: it repairs a ring but cannot build one'})
        if name != rings.name:
            set_rings(name)
        panel.heading('Copies')
        copies = panel.slider('copies  [ ]', rings.n_copies, 1, MAX_COPIES,
                              'Identical groups with identical values. Restarts')
        separate = panel.checkbox('start separate  [M]', rings.separate, 'Off: one mixed crowd, '
                                  'where identical twins pull together and no ring forms. Restarts')
        if (copies, separate) != (rings.n_copies, rings.separate):
            set_rings(copies=copies, separate=separate)
        panel.heading('Rule  [L]')
        rings.rule = panel.choice(
            {'original': 'one leader per preference', 'softmax': 'softmax blend of leaders'}, rings.rule,
            {'original': 'The rule of sim_minimal', 'softmax': 'As blurred as in training'})
        everyone = len(rings.pos) - 1
        rings.n_nbr = panel.slider('neighbours', rings.n_nbr, 1, everyone, 'How many of the nearest '
                                   f'each particle sees, up to all {everyone}. The values were '
                                   f'trained with {rings.trained}', everyone > 60)
        rings.strangers = panel.slider('strangers  [S]', rings.strangers, 0, 8, 'Random particles '
                                       'each one also sees per step. Not part of the training')

    def draw_panel(info):
        if panel.begin('Shape builder'):
            panel.heading('Program  [G]')
            now = 'rings' if world is rings else 'shapes'
            if panel.choice({'shapes': 'shape builder: right distances', 'rings': 'trained rings: '
                             'only pull and push'}, now, {}) != now:
                switch()
            if panel.button('Pause  [Space]' if st['running'] else 'Run  [Space]'):
                st['running'] = not st['running']
            st['restart'] |= panel.button('Restart  [R]', 'New random start, same settings', True)
            st['scatter'] |= panel.button('Scatter  [X]', 'Throw a third of the particles '
                                          'around and wipe their memory. Does it heal?', True)
            if world is rings:
                ring_settings()
            else:
                shape_settings()
            panel.heading('View')
            by_copy = panel.checkbox('colour by copy  [C]', st['by_copy'],
                                     'One colour per copy of the shape found, grey for the rest')
            st['fresh'] |= by_copy != st['by_copy']
            st['by_copy'] = by_copy
            if world is builder:
                st['rotate'] = panel.checkbox('auto-rotate 3D', st['rotate'])
            st['every'] = panel.slider('steps per frame', st['every'], 1, 50, 'Up / Down keys')
            panel.heading('Now')
            panel.text(info)
            if st['note']:
                panel.text(st['note'])
        panel.end()

    def load_target():
        buf_pref.write(pad3(world.prefs).tobytes())
        buf_prefcol.write(pref_colours(world.prefs).tobytes())

    load_target()
    st['fresh'] = True                  # measure again on the next frame
    misfit, sizes, labels = 0.0, [], np.full(len(world.pos), -1)
    frames, fps, sps, counted = 0, 0.0, 0.0, 0
    t_rate = t_last = time.perf_counter()
    t_measure, half, mid = 0.0, None, None

    while not glfw.window_should_close(window):
        glfw.poll_events()
        if st['rebuild'] or st['restart']:
            if st['rebuild']:
                try:
                    world.prefs = np.asarray(target(), np.float64)
                    st['note'] = ''
                except ValueError as e:
                    st['note'] = str(e)
                load_target()
            world.reset()
            st.update(rebuild=False, restart=False, fresh=True)
            half = None
        if st['new_view']:                   # other particles, or another number of them
            load_target()
            st.update(new_view=False, fresh=True)
            half = None
        if st['scatter']:
            world.scatter()
            st.update(scatter=False, fresh=True)
        if st['running']:
            until = time.perf_counter() + 0.25     # keep the window responsive
            for _ in range(st['every']):
                try:
                    world.step()
                except RuntimeError as e:
                    st.update(running=False, note=f'Stopped: {e}. Press R to restart.')
                    break
                counted += 1
                if time.perf_counter() > until:
                    break

        now = time.perf_counter()
        if st['rotate'] and st['drag'] is None:
            st['yaw'] += np.radians(12) * (now - t_last)
        dt, t_last = now - t_last, now
        if st['fresh'] or (st['running'] and now - t_measure > MEASURE_EVERY):
            misfit = world.misfit()
            labels, sizes = world.copies()
            st['fresh'], t_measure = False, now
        buf_col.write((copy_colours(labels) if st['by_copy'] else pref_colours(world.prefs)).tobytes())

        # Follow the particles smoothly, ignoring a few stragglers
        middle = np.median(world.pos, 0)
        reach = 1.08 * max(np.percentile(np.abs(world.pos - middle), 99.5), 1e-3)
        ease = 1.0 if half is None or len(mid) != len(middle) else 1 - np.exp(-4 * dt)
        half = reach if ease == 1.0 else half + ease * (reach - half)
        mid = middle if ease == 1.0 else mid + ease * (middle - mid)
        view = pad3((world.pos - mid) * (st['zoom'] / half))
        buf_pos.write(view.tobytes())

        fb_w, fb_h = glfw.get_framebuffer_size(window)
        retina = fb_w / max(glfw.get_window_size(window)[0], 1)
        left = round(COLUMN * retina) if st['panel'] else 0
        half_w = max((fb_w - left) // 2, 1)
        aspect = half_w / max(fb_h, 1)
        count = len(world.pos)
        size = 3.2 * retina * float(np.clip((2000 / count) ** 0.5, 1, 4))
        cam = camera(st['yaw'], st['pitch'], aspect).tobytes()
        front = flat(1.0, aspect).tobytes()
        ctx.screen.use()
        ctx.scissor = None
        ctx.viewport = (0, 0, fb_w, fb_h)
        ctx.clear(0, 0, 0)
        ctx.enable_only(moderngl.PROGRAM_POINT_SIZE | moderngl.DEPTH_TEST)
        points['size'] = size
        ctx.viewport = (left, 0, half_w, fb_h)
        points['mvp'].write(cam if world.dim == 3 else front)
        vao_space.render(moderngl.POINTS, vertices=count)
        ctx.viewport = (left + half_w, 0, half_w, fb_h)
        if world.prefs.shape[1] == 3:
            points['mvp'].write(cam)
            lines['mvp'].write(cam)
            vao_axes.render(moderngl.LINES)
        else:
            points['mvp'].write(flat(1.15, aspect).tobytes())
        vao_pref.render(moderngl.POINTS, vertices=count)
        ctx.viewport = (0, 0, fb_w, fb_h)

        found = f'{len(sizes)} (cover {np.mean(labels >= 0):.0%})'
        if world.prefs.shape[1] != world.dim:
            found = 'n/a (shape and world differ in dimension)'
        if world is rings:
            found = f'{len(sizes)} of {rings.n_copies}'
        if st['panel']:
            draw_panel(f'step {world.steps}   {sps:.0f} steps/s   {fps:.0f} fps\n'
                       f'{"rings" if world is rings else "copies"} found: {found}\n'
                       f'misfit: {misfit:.2f}  (0 = perfect)')
        else:
            panel.skip()
        glfw.swap_buffers(window)

        frames += 1
        if now - t_rate >= 1.0:
            fps, sps = frames / (now - t_rate), counted / (now - t_rate)
            frames, counted, t_rate = 0, 0, now
        if world is rings:
            glfw.set_window_title(window, f'trained rings  {RINGS[rings.name]}  step {rings.steps}  '
                                  f'rings {len(sizes)} of {rings.n_copies}')
            continue
        partners = {'nearest': f'nearest {world.n_nbr}+{world.strangers}',
                    'similar': f'similar {world.keep}+{world.strangers}',
                    'pairs': f'pairs {world.n_pairs}'}[world.partners]
        glfw.set_window_title(window, (
            f"sim_shapes [{'running' if st['running'] else 'paused'}]  {st['shape']}  "
            f"{partners}  lengths: {world.length}  {world.dim}D  step {world.steps}  "
            f"copies {len(sizes)}  misfit {misfit:.2f}  {sps:.0f} steps/s"))

    panel.close()
    glfw.terminate()


if __name__ == '__main__':
    main()
