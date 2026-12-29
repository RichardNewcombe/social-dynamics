"""
Minimal real-time viewer. Left: particles in space, with the neighbourhood of
one picked particle drawn on top. Right: fading trails, a close-up of that
neighbourhood, or the 3D preference space with each particle at its preference
vector, coloured by how much it moves (see movestats.py).

    python -m sim_minimal              # the original law
    python -m sim_minimal electric     # or gravity, magnet, bonds (forces.py)
    python -m sim_minimal slots        # bonds that fill up (slots.py)
    python -m sim_minimal gravity 20000     # any number of particles

Every option is in the clickable panel at the top left (hover for what it
does; drag its title to move it). The same options as keys:
  H           hide / show the panel
  Space pause, R reset, Q/Esc quit
  Up/Down     render every N steps (+1 / -1, hold to repeat)
  Click       pick the particle whose neighbourhood is shown (left or close-up)
  N           show / hide the neighbourhood: rings = its edges, bright = seen,
              blue line = pulls the picked one closer, orange = pushes it away
  - / =       smaller / larger neighbourhood (each law has its own measure)
  P           right panel: trails -> neighbourhood close-up -> 3D preferences
              -> traces (when they are on)
  C           left panel colours: preferences <-> movement measure
  M           movement measure: spread / confinement / speed
  [ / ]       movement window W (halve / double, in steps)
  F           law: follow the leader -> electric -> gravity -> magnet -> bonds
              -> slots
  A           electric and gravity: average the directions, as the original rule
              does, instead of adding up pulls that weaken with distance
  L           electric and gravity: one leader per preference <-> everyone
  , / .       electric and gravity: how softly leaders are chosen (one leader
              .. everyone); small = the highest values drown out the rest
  X           particles: 2,000 <-> 20,000 (starts again). Same spacing-to-size
              ratios, so 20,000 is a larger piece of the same world
  J           jiggle: off -> 0.01 -> 0.02 -> 0.04 (not for follow the leader)
              the keys below belong to follow the leader only
  L           rule: highest value leads -> loudest, + or - -> best / worst
              match -> softmax
  W           respond in proportion to: own x leader's value -> own value
              -> leader's value -> neither (signs alone)
  G           hear beyond the crowd, so that groups react to each other: off ->
              far leaders (far.py) -> traces people leave behind (traces.py)
  T           colour everyone by their crowd's voice, so a group is one colour
  , / .       softmax temperature tau (halve / double); small = one clear
              leader, large = a blend of all 21 neighbours
  B           pulls: one-sided <-> mutual (both ends of a link move)
  V           step: direct <-> solved (anticipates the leaders' own moves)
              L, W, B and V take effect at once and can be combined (see solve.py)
  O           3D auto-rotate on/off (drag in the right panel to rotate)
  Axes are labelled +p0/-p0 etc. at each end (p0 red, p1 green, p2 blue)
Window title shows the rule, step count, speed and the colour scale.
"""

import sys
import time
import moderngl
import numpy as np

from . import far, forces, sim, slots, solve, traces
from .neighbours import look
from .movestats import MoveStats, MODES, colors_for
from .panel import Panel, COLUMN
from .window import glfw

TRAIL_DECAY = 0.98
POINT_SIZE = 3.0              # at sim.N particles; smaller when there are more
COUNTS = sim.N, 10 * sim.N
PREF_POINT_SIZE = 6.0
TAU_RANGE = 0.005, 2.0
SOFTNESS = 0.01, 10.0         # the slider's ends stand for one leader and everyone
VIEWS = 'trails', 'closeup', 'prefs', 'traces'
FAR = {False: 'Off (original)', 'people': 'Far leaders, as they are now', 'traces': 'Traces people leave behind'}
TINTS = {'group': 'Group (strong bonds)', 'unit': 'Unit (either bond)',
         'cluster': 'Cluster (touching)', 'slots': 'Number of slots'}
TOWARD, AWAY = (0.35, 0.75, 1.0), (1.0, 0.55, 0.15)     # line colours
JIGGLES = 0.0, 0.01, 0.02, 0.04
LAWS = {'leader': 'Follow the leader', 'electric': 'Electric: opposites attract',
        'gravity': 'Gravity: like attracts like', 'magnet': 'Magnets that can turn',
        'bonds': 'Strong near, weak far', 'slots': 'Bond slots that fill up'}
LAW_TIPS = {
    'leader': 'The original: respond to the highest values among the 21 nearest',
    'electric': 'Opposite values attract, similar values repel. Clumps cancel\n'
                'out inside, so outsiders feel only what is left over',
    'gravity': 'Similar values attract, opposite values repel. Nothing cancels:\n'
               'bigger clumps pull harder',
    'magnet': 'Each particle is a small magnet; colour shows where it points.\n'
              'Preference 0 sets its strength',
    'bonds': 'Similar particles bond firmly when close. Beyond that, a weak\n'
             'version of follow the leader',
    'slots': 'Each particle has 1 to 4 bond slots, and a bond uses one up on both.\n'
             'Full groups can only join by weaker ties: groups in units in clusters'}

POINT_VERT = '''
#version 410 core
in vec2 in_pos;
in vec3 in_color;
uniform float size;
out vec3 v_color;
void main() {
    gl_Position = vec4(in_pos * 2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = size;
    v_color = in_color;
}
'''

DOT_FRAG = '''
#version 410 core
in vec3 v_color;
out vec4 fragColor;
void main() {
    vec2 pc = gl_PointCoord * 2.0 - 1.0;
    if (dot(pc, pc) > 1.0) discard;
    fragColor = vec4(v_color, 1.0);
}
'''

SPLAT_FRAG = '''
#version 410 core
in vec3 v_color;
out vec4 fragColor;
void main() {
    vec2 pc = gl_PointCoord * 2.0 - 1.0;
    float a = 1.0 - dot(pc, pc);
    if (a < 0.0) discard;
    fragColor = vec4(v_color * a, a);
}
'''

QUAD_VERT = '''
#version 410 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_pos * 0.5 + 0.5;
}
'''

# mode 0: decay the trail; mode 1: display it with an HDR clamp
QUAD_FRAG = '''
#version 410 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D tex;
uniform float decay;
uniform int mode;
void main() {
    vec3 c = texture(tex, v_uv).rgb;
    if (mode == 0) { c *= decay; }
    else { float m = max(c.r, max(c.g, c.b)); if (m > 1.0) c /= m; }
    fragColor = vec4(c, 1.0);
}
'''

# 3D preference space: points and axis lines through one camera matrix
VERT_3D = '''
#version 410 core
in vec3 in_p;
in vec3 in_color;
uniform mat4 mvp;
out vec3 v_color;
void main() {
    gl_Position = mvp * vec4(in_p, 1.0);
    gl_PointSize = %.1f;
    v_color = in_color;
}
''' % PREF_POINT_SIZE

LINE_FRAG = '''
#version 410 core
in vec3 v_color;
out vec4 fragColor;
void main() { fragColor = vec4(v_color, 1.0); }
'''


# The picked particle's surroundings. Close-up: every particle, placed relative
# to the picked one the short way round the edge. Overlay: rings, lines, dots.
CLOSE_VERT = '''
#version 410 core
in vec2 in_pos;
in vec3 in_color;
in float in_seen;
uniform vec2 centre;
uniform float zoom;
uniform float size;
out vec3 v_color;
void main() {
    vec2 d = in_pos - centre;
    gl_Position = vec4((d - round(d)) * zoom, 0.0, 1.0);
    gl_PointSize = size;
    v_color = in_color * mix(0.3, 1.0, in_seen);
}
'''

OVERLAY_VERT = '''
#version 410 core
in vec2 in_pos;
in vec3 in_color;
uniform vec2 origin;
uniform float scale;
uniform float size;
out vec3 v_color;
void main() {
    gl_Position = vec4(in_pos * scale + origin, 0.0, 1.0);
    gl_PointSize = size;
    v_color = in_color;
}
'''


def overlay(seen, colors, i, d):
    """Vertices (x, y, r, g, b), x and y relative to the picked particle i:
    lines (rings, then one per pull), then dots (the seen ones, then i)."""
    a = np.linspace(0, 2 * np.pi, 97)
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    ring = np.stack([ring[:-1], ring[1:]], 1).reshape(-1, 2)
    grey = np.full((len(ring), 3), 0.55)
    lines = [np.hstack([ring * r * d, grey]) for r in seen['circles']]
    size = np.linalg.norm(seen['pulls'], axis=1)
    if size.max(initial=0) > 0:
        on = size > 0.02 * size.max()
        towards = (seen['pulls'] * seen['offsets']).sum(1)[on] > 0
        shade = (0.25 + 0.75 * np.sqrt(size[on] / size.max()))[:, None]
        col = np.where(towards[:, None], TOWARD, AWAY) * shade
        ends = np.hstack([seen['offsets'][on] * d, col])
        starts = np.hstack([np.zeros((len(ends), 2)), col])
        lines.append(np.stack([starts, ends], 1).reshape(-1, 5))
    dots = np.vstack([np.hstack([seen['offsets'] * d, colors[seen['ids']]]), [[0, 0, 1, 1, 1]]])
    lines = np.vstack(lines)
    return np.vstack([lines, dots]).astype('f4'), len(lines), len(dots)


def axes_geometry():
    """Cube [-1,1]^3 in grey, plus axes through the origin coloured like the
    preference colours (dim0 red, dim1 green, dim2 blue). Bright half of
    each axis is the positive side."""
    verts, cols = [], []
    grey = (0.3, 0.3, 0.3)
    for a in range(3):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                p, q = [0, 0, 0], [0, 0, 0]
                b, c = [d for d in range(3) if d != a]
                p[a], q[a] = -1, 1
                p[b] = q[b] = s1
                p[c] = q[c] = s2
                verts += [p, q]
                cols += [grey, grey]
    for a in range(3):
        bright = [0.0, 0.0, 0.0]
        bright[a] = 1.0
        dim = [x * 0.35 for x in bright]
        neg, zero, pos = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        neg[a], pos[a] = -1.25, 1.25
        verts += [neg, zero, zero, pos]
        cols += [dim, dim, bright, bright]
    return np.array(verts, 'f4'), np.array(cols, 'f4')


# Axis-end labels: text quads drawn flat on the screen at projected points
LABEL_VERT = '''
#version 410 core
in vec2 in_pos;
in vec2 in_uv;
in vec3 in_color;
out vec2 v_uv;
out vec3 v_color;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_uv;
    v_color = in_color;
}
'''

LABEL_FRAG = '''
#version 410 core
in vec2 v_uv;
in vec3 v_color;
out vec4 fragColor;
uniform sampler2D tex;
void main() {
    float a = texture(tex, v_uv).r;
    if (a < 0.02) discard;
    fragColor = vec4(v_color, a);
}
'''

LABEL_DIST = 1.42   # labels sit just beyond the axis ends (axes reach 1.25)


def make_labels(ctx, px):
    """Render '+p0', '-p0', ... into one texture strip (one label per row).
    Returns the texture, the label list [(text, 3D anchor, colour)], and the
    size of one label cell in pixels."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=px)
    labels = []
    for a in range(3):
        for sign, scale in (('+', 1.0), ('-', 0.8)):
            anchor = [0.0, 0.0, 0.0]
            anchor[a] = LABEL_DIST if sign == '+' else -LABEL_DIST
            colour = [0.0, 0.0, 0.0]
            colour[a] = scale
            if a == 2:              # pure blue is hard to read on black
                colour = [0.35 * scale, 0.55 * scale, 1.0 * scale]
            labels.append((f'{sign}p{a}', anchor, colour))
    boxes = [font.getbbox(t) for t, _, _ in labels]
    w = max(b[2] for b in boxes) + 6
    h = max(b[3] for b in boxes) + 6
    img = Image.new('L', (w, h * len(labels)))
    draw = ImageDraw.Draw(img)
    for i, (t, _, _) in enumerate(labels):
        draw.text((3, i * h + 3), t, fill=255, font=font)
    tex = ctx.texture(img.size, 1, img.tobytes())
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    return tex, labels, w, h


def label_quads(labels, mvp_t, cell_w, cell_h, vp_w, vp_h):
    """Two triangles per label, centred on its projected 3D anchor.
    Image row 0 is texture v = 0, so the top of each label is its smaller v."""
    m = mvp_t.T.astype(np.float64)
    n = len(labels)
    hx, hy = cell_w / vp_w, cell_h / vp_h      # half-size in NDC (= px / (vp/2))
    out = []
    for i, (_, anchor, col) in enumerate(labels):
        c = m @ np.array([*anchor, 1.0])
        x, y = c[0] / c[3], c[1] / c[3]
        v_top, v_bot = i / n, (i + 1) / n
        tl = (x - hx, y + hy, 0.0, v_top)
        tr = (x + hx, y + hy, 1.0, v_top)
        bl = (x - hx, y - hy, 0.0, v_bot)
        br = (x + hx, y - hy, 1.0, v_bot)
        for v in (tl, bl, tr, tr, bl, br):
            out.append((*v, *col))
    return np.array(out, 'f4')


def camera(yaw, pitch, aspect):
    """Perspective camera looking at the origin; returns the matrix
    transposed, ready to upload (OpenGL wants column-major)."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]])
    rx = np.array([[1, 0, 0, 0], [0, cp, -sp, 0], [0, sp, cp, 0], [0, 0, 0, 1]])
    view = np.eye(4)
    view[2, 3] = -5.5
    f = 1.0 / np.tan(np.radians(35) / 2)
    near, far = 0.1, 20.0
    proj = np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]])
    return (proj @ view @ rx @ ry).T.astype('f4')


def angle_colors(angle):
    """Red, green, blue round the circle of directions."""
    return (0.5 + 0.5 * np.cos(angle[:, None] - 2 * np.pi / 3 * np.arange(3))).astype(np.float32)


def label_colors(labels):
    """A colour per group that stays while its lowest-numbered member does;
    particles on their own are grey."""
    a = 2 * np.pi * (labels * 0.61803399 % 1)
    c = 0.62 + 0.38 * np.cos(a[:, None] - 2 * np.pi / 3 * np.arange(3))
    c[np.bincount(labels)[labels] < 2] = 0.4
    return c.astype(np.float32)


SLOT_COLORS = np.array([[0.55, 0.55, 0.55], [0.35, 0.75, 1.0], [1.0, 0.85, 0.3], [1.0, 0.4, 0.45]], 'f4')


def bond_lines(pos, bonded, centre=None):
    """Line vertices (x, y, r, g, b) for the strong and second bonds; with a
    centre, x and y are relative to it."""
    out = []
    for kind, col in enumerate(((1.0, 1.0, 1.0), (0.3, 0.6, 1.0))):
        i, j = bonded.bonds(kind).T
        a, b = pos[i], pos[j] - pos[i]
        if centre is not None:
            a = a - centre - np.round(a - centre)
        ends = np.stack([a, a + b - np.round(b)], 1).reshape(-1, 2)     # the short way round
        out.append(np.hstack([ends, np.tile(col, (len(ends), 1))]))
    return np.vstack(out).astype('f4')


def softness_at(value):
    """What a place on the softness slider means: its ends are 0 and infinity."""
    lo, hi = SOFTNESS
    return 0.0 if value <= lo * 1.001 else forces.EVERYONE if value >= hi * 0.999 else value


def main():
    law = sys.argv[1] if len(sys.argv) > 1 else 'leader'
    if law not in LAWS:
        raise SystemExit(f"unknown law '{law}': choose from {', '.join(LAWS)}")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else sim.N
    if not 200 <= n <= 100000:
        raise SystemExit('particles: choose from 200 to 100000')
    most = max(n, *COUNTS)         # the buffers have room for this many
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")
    if glfw.get_monitors():
        screen = glfw.get_video_mode(glfw.get_primary_monitor()).size
        h = min(screen.height - 130, (screen.width - 20 - COLUMN) // 2)
    else:
        h = 700   # no monitor reported (e.g. display asleep)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
    glfw.window_hint(glfw.DEPTH_BITS, 24)
    window = glfw.create_window(COLUMN + 2 * h, h, "sim_minimal", None, None)
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    fb_w, fb_h = glfw.get_framebuffer_size(window)
    # panel column, then two square views, all in framebuffer pixels
    panel_w = round(COLUMN * fb_w / glfw.get_window_size(window)[0])
    view_w = (fb_w - panel_w) // 2
    ctx = moderngl.create_context(require=410)

    # Particle buffers (colour = first 3 prefs mapped to RGB; prefs never change)
    def begin(n):
        pos, prefs = sim.init(n=n)
        vbo_pos.write(pos.astype(np.float32).tobytes())
        colors = np.clip((prefs[:, :3] + 1.0) * 0.5, 0, 1).astype(np.float32)
        vbo_col.write(colors.tobytes())
        vbo_pref.write(prefs[:, :3].astype(np.float32).tobytes())
        dots['size'].value = splat['size'].value = max(1.5, POINT_SIZE * np.sqrt(sim.N / n))
        return (pos, prefs, colors, forces.start_angles(n), np.random.default_rng(0),
                slots.Slots(prefs), 1 / np.sqrt(n))

    middle = lambda pos: int(((pos - 0.5) ** 2).sum(1).argmin())
    vbo_pos = ctx.buffer(reserve=most * 2 * 4)
    vbo_col, vbo_move, vbo_pref = (ctx.buffer(reserve=most * 3 * 4) for _ in range(3))
    dots = ctx.program(vertex_shader=POINT_VERT, fragment_shader=DOT_FRAG)
    splat = ctx.program(vertex_shader=POINT_VERT, fragment_shader=SPLAT_FRAG)
    pos, prefs, colors, angle, kicks, bonded, spacing = begin(n)
    stats = MoveStats(pos)
    vao_dots = ctx.vertex_array(dots, [(vbo_pos, '2f', 'in_pos'), (vbo_col, '3f', 'in_color')])
    vao_dots_move = ctx.vertex_array(dots, [(vbo_pos, '2f', 'in_pos'), (vbo_move, '3f', 'in_color')])
    vao_splat = ctx.vertex_array(splat, [(vbo_pos, '2f', 'in_pos'), (vbo_col, '3f', 'in_color')])

    prog_3d = ctx.program(vertex_shader=VERT_3D, fragment_shader=DOT_FRAG)
    prog_line = ctx.program(vertex_shader=VERT_3D, fragment_shader=LINE_FRAG)
    vao_pref = ctx.vertex_array(prog_3d, [(vbo_pref, '3f', 'in_p'), (vbo_move, '3f', 'in_color')])
    ax_v, ax_c = axes_geometry()
    vao_axes = ctx.vertex_array(prog_line, [(ctx.buffer(ax_v.tobytes()), '3f', 'in_p'),
                                            (ctx.buffer(ax_c.tobytes()), '3f', 'in_color')])
    retina = fb_w / glfw.get_window_size(window)[0]
    prog_close = ctx.program(vertex_shader=CLOSE_VERT, fragment_shader=DOT_FRAG)
    prog_dots = ctx.program(vertex_shader=OVERLAY_VERT, fragment_shader=DOT_FRAG)
    prog_lines = ctx.program(vertex_shader=OVERLAY_VERT, fragment_shader=LINE_FRAG)
    vbo_seen = ctx.buffer(reserve=most * 4)
    vbo_over = ctx.buffer(reserve=(4 * 200 + 4 * most) * 5 * 4)
    vao_close, vao_close_move = (ctx.vertex_array(prog_close, [
        (vbo_pos, '2f', 'in_pos'), (c, '3f', 'in_color'), (vbo_seen, '1f', 'in_seen')])
        for c in (vbo_col, vbo_move))
    vao_lines, vao_marks = (ctx.vertex_array(p, [(vbo_over, '2f 3f', 'in_pos', 'in_color')])
                            for p in (prog_lines, prog_dots))
    vbo_bonds = ctx.buffer(reserve=most * slots.MOST * 2 * 5 * 4)
    vao_bonds = ctx.vertex_array(prog_lines, [(vbo_bonds, '2f 3f', 'in_pos', 'in_color')])
    label_tex, labels, cell_w, cell_h = make_labels(ctx, int(15 * retina))
    prog_label = ctx.program(vertex_shader=LABEL_VERT, fragment_shader=LABEL_FRAG)
    prog_label['tex'] = 1
    vbo_label = ctx.buffer(reserve=len(labels) * 6 * 7 * 4)
    vao_label = ctx.vertex_array(prog_label, [(vbo_label, '2f 2f 3f', 'in_pos', 'in_uv', 'in_color')])

    quad = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=QUAD_FRAG)
    quad_vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4').tobytes())
    vao_quad = ctx.vertex_array(quad, [(quad_vbo, '2f', 'in_pos')])
    quad['tex'] = 0
    quad['decay'] = TRAIL_DECAY

    # Ping-pong half-float trail textures
    def make_trail():
        tex = ctx.texture((view_w, fb_h), 3, dtype='f2')
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return tex, ctx.framebuffer(color_attachments=[tex])
    trail, trail2 = make_trail(), make_trail()
    for _, fbo in (trail, trail2):
        fbo.use()
        ctx.clear(0, 0, 0)
    ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)

    state = dict(running=True, render_every=1, reset=False, view='trails',
                 color_move=False, mode=0, rotate=True,
                 rule='highest', weigh='both', mutual=False, solve=False, tau=solve.TAU,
                 n_nbr=sim.N_NBR, within=solve.NO_LIMIT, reach=forces.REACH,
                 bond_reach=forces.BOND_REACH, n_far=forces.N_FAR,
                 far=False, far_strength=far.STRENGTH, trace_strength=traces.STRENGTH, far_reach=far.REACH,
                 apart=far.APART, crowd=True, by_crowd=False,
                 lasts=traces.LASTS, skip=True,
                 near=True, picked=middle(pos), zoom=None, n=n,
                 law=law, pull=forces.PULL, room=forces.ROOM, jiggle=0.0,
                 max_move=forces.MAX_MOVE, average=False,
                 softness=forces.EVERYONE,
                 ones=slots.ONES, second=slots.SECOND, limit=True, weak=slots.WEAK,
                 weak_reach=slots.WEAK_REACH, slot_jiggle=slots.JIGGLE, tint='group',
                 panel=True,
                 yaw=np.radians(35), pitch=np.radians(20), drag=None)

    def on_key(win, key, scancode, action, mods):
        if panel.wants_keyboard():
            return                 # typing a number into a slider
        if action == glfw.REPEAT and key in (glfw.KEY_UP, glfw.KEY_DOWN,
                                             glfw.KEY_MINUS, glfw.KEY_EQUAL):
            action = glfw.PRESS  # holding these keeps stepping
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            state['running'] = not state['running']
        elif key == glfw.KEY_R:
            state['reset'] = True
        elif key == glfw.KEY_UP:
            state['render_every'] += 1
        elif key == glfw.KEY_DOWN:
            state['render_every'] = max(1, state['render_every'] - 1)
        elif key == glfw.KEY_P:
            views = VIEWS if state['far'] == 'traces' and state['law'] == 'leader' else VIEWS[:3]
            state['view'] = views[(VIEWS.index(state['view']) + 1) % len(views)]
        elif key == glfw.KEY_N:
            state['near'] = not state['near']
        elif key in (glfw.KEY_MINUS, glfw.KEY_EQUAL):
            name, lo, hi, by = {'leader': ('n_nbr', 1, 100, 1), 'bonds': ('n_far', 1, 100, 1),
                                'slots': ('weak_reach', 1.0, 5.0, 0.5)}.get(state['law'], ('reach', 1.0, 20.0, 0.5))
            state[name] = min(hi, max(lo, state[name] + (by if key == glfw.KEY_EQUAL else -by)))
        elif key == glfw.KEY_C:
            state['color_move'] = not state['color_move']
        elif key == glfw.KEY_M:
            state['mode'] = (state['mode'] + 1) % len(MODES)
        elif key == glfw.KEY_LEFT_BRACKET:
            stats.window = max(10, stats.window // 2)
        elif key == glfw.KEY_RIGHT_BRACKET:
            stats.window = min(20000, stats.window * 2)
        elif key == glfw.KEY_F:
            laws = list(LAWS)
            state['law'] = laws[(laws.index(state['law']) + 1) % len(laws)]
        elif key == glfw.KEY_A:
            state['average'] = not state['average']
        elif key == glfw.KEY_X:
            state['n'] = COUNTS[0] if state['n'] == COUNTS[1] else COUNTS[1]
        elif key == glfw.KEY_J:
            name = 'slot_jiggle' if state['law'] == 'slots' else 'jiggle'
            state[name] = next((j for j in JIGGLES if j > state[name] + 1e-6), 0.0)
        elif key == glfw.KEY_L and state['law'] in ('electric', 'gravity'):
            state['softness'] = 0.0 if state['softness'] > 0 else forces.EVERYONE
        elif key in (glfw.KEY_COMMA, glfw.KEY_PERIOD) and state['law'] in ('electric', 'gravity'):
            now = min(max(state['softness'], SOFTNESS[0]), SOFTNESS[1])
            state['softness'] = softness_at(now * (2 if key == glfw.KEY_PERIOD else 0.5))
        elif key == glfw.KEY_L:
            rules = solve.RULES
            state['rule'] = rules[(rules.index(state['rule']) + 1) % len(rules)]
        elif key == glfw.KEY_G:
            state['far'] = list(FAR)[(list(FAR).index(state['far']) + 1) % len(FAR)]
        elif key == glfw.KEY_T:
            state['by_crowd'] = not state['by_crowd']
        elif key == glfw.KEY_W:
            weighs = solve.WEIGHS
            state['weigh'] = weighs[(weighs.index(state['weigh']) + 1) % len(weighs)]
        elif key == glfw.KEY_COMMA:
            state['tau'] = max(TAU_RANGE[0], state['tau'] / 2)
        elif key == glfw.KEY_PERIOD:
            state['tau'] = min(TAU_RANGE[1], state['tau'] * 2)
        elif key == glfw.KEY_B:
            state['mutual'] = not state['mutual']
        elif key == glfw.KEY_V:
            state['solve'] = not state['solve']
        elif key == glfw.KEY_H:
            state['panel'] = not state['panel']
        elif key == glfw.KEY_O:
            state['rotate'] = not state['rotate']
        elif key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            glfw.set_window_should_close(win, True)
    glfw.set_key_callback(window, on_key)

    # Click a particle to see its neighbourhood; drag the 3D view to rotate it
    def on_button(win, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        x, y = glfw.get_cursor_pos(win)
        if action == glfw.RELEASE:
            state['drag'] = None
        elif not panel.wants_mouse() and x > COLUMN:
            w, h = glfw.get_window_size(win)
            side = (w - COLUMN) / 2
            right = x > COLUMN + side
            if right and state['view'] == 'prefs':
                state['drag'] = (x, y)
            elif not right or (state['view'] == 'closeup' and state['zoom']):
                at = np.array([(x - COLUMN) % side / side, 1 - y / h])
                if right:
                    at = pos[state['picked']] + (2 * at - 1) / state['zoom']
                gap = pos - at
                state['picked'] = int(((gap - np.round(gap)) ** 2).sum(1).argmin())
                state['near'] = True
    glfw.set_mouse_button_callback(window, on_button)

    def on_cursor(win, x, y):
        if state['drag'] is not None:
            x0, y0 = state['drag']
            state['yaw'] += (x - x0) * 0.01
            state['pitch'] = float(np.clip(state['pitch'] + (y - y0) * 0.01, -1.5, 1.5))
            state['drag'] = (x, y)
    glfw.set_cursor_pos_callback(window, on_cursor)
    panel = Panel(window)          # after the callbacks: it passes events on

    seen_now = []                  # what the picked particle sees, this frame
    levels_now = []                # groups, units and clusters, this frame (law 'slots')

    def draw_leader_options():
        panel.heading('Rule  [L]')
        state['rule'] = panel.choice(
            {'highest': 'Highest value leads', 'loudest': 'Loudest leads, + or -',
             'bestworst': 'Best and worst match',
             'softmax': 'Softmax (smooth highest value)'},
            state['rule'],
            {'highest': 'The original: in each preference, respond to the neighbour\n'
                        'with the highest value (toward it if signs match, else away)',
             'loudest': 'In each preference, respond to the neighbour with the\n'
                        'strongest value of either sign, so strong negative voices\n'
                        'are heard too',
             'bestworst': 'In each preference, move toward the best match and\n'
                          'away from the worst match',
             'softmax': 'In each preference every neighbour leads a little, the\n'
                        'highest values most. Tau sets how sharp that is'})
        if state['rule'] == 'softmax':
            state['tau'] = panel.slider_float(
                'Tau  [ , / . ]', state['tau'], *TAU_RANGE,
                'Small: close to one leader, the original rule.\n'
                'Large: a blend of all 21 neighbours', log=True)
        panel.text('Respond in proportion to  [W]')
        state['weigh'] = panel.choice(
            {'both': 'Own x leader (original)', 'own': 'Own strength only',
             'leader': "Leader's voice only", 'signs': 'Neither: signs alone'},
            state['weigh'],
            {'both': 'Own value times the leader\'s value',
             'own': 'How much I care: own value, and only the sign of the leader',
             'leader': 'How loud they are: the leader\'s value, and only my own sign',
             'signs': 'Everyone at full strength. In all four, same signs attract\n'
                      'and opposite signs repel'})
        state['mutual'] = panel.checkbox(
            'Mutual pulls  [B]', state['mutual'],
            'Both ends of a link move. Off: only the follower moves')
        state['solve'] = panel.checkbox(
            'Solved step  [V]', state['solve'],
            "Move to where the leaders will be, not where they are:\n"
            'one linear solve per step. Slower')
        panel.heading('Beyond the crowd  [G]')
        state['far'] = panel.choice(FAR, state['far'], {
            False: 'In a group larger than the number of nearest, everyone hears only\n'
                   'their own group, so groups cannot react to each other',
            'people': 'Also follow one faint far leader per preference. Groups gather,\n'
                      'and slowly merge. Try it with "Loudest leads"',
            'traces': 'Everyone leaves fading traces of what they stand for; follow the\n'
                      'loudest place farther off. Groups gather and mostly stay apart'})
        if state['far']:
            state['crowd'] = panel.choice(
                {True: 'Speak for the crowd', False: 'Speak for oneself'}, state['crowd'],
                {True: 'Far away, each one stands for the average of those around it.\n'
                       'Members of a group then respond alike and it moves as one',
                 False: 'Far away, each one still stands for its own values'})
            how = 'trace_strength' if state['far'] == 'traces' else 'far_strength'
            state[how] = panel.slider_typed(
                'Strength', state[how], 0.01, 1.0, 10.0,
                'Compared with the pull of near leaders', log=True)
            state['far_reach'] = panel.slider_float(
                'Hear out to', state['far_reach'], 1.0, 20.0, 'In average spacings')
            state['apart'] = panel.slider_float(
                'Keep apart', state['apart'], 0.0, 8.0,
                'Move away from far leaders closer than this, in average spacings,\n'
                'so that groups gather without merging. Below 1: off')
            if state['far'] == 'traces':
                state['lasts'] = panel.slider(
                    'Traces last', state['lasts'], 1, 20000,
                    'Steps until a trace has faded to a third. Longer: groups stay\n'
                    'apart better and move less', log=True)
                state['skip'] = panel.checkbox(
                    'Skip places I have been', state['skip'],
                    'Off: groups partly follow their own trail, and slow down')

    def draw_slot_options():
        panel.heading('Slots')
        state['limit'] = panel.checkbox(
            'Bonds use up slots', state['limit'],
            'Off: no limit on bonds, for comparison. Everything that touches\n'
            'then fuses, and there is only one level')
        if state['limit']:
            state['ones'] = panel.slider_float(
                'One strong slot', state['ones'], 0.0, 1.0,
                'Share of particles with a single strong slot; the rest have 2 to 4.\n'
                'More of them: smaller groups. Preference 0 decides who')
            state['second'] = panel.slider_float(
                'Have second bond', state['second'], 0.0, 1.0,
                'Share of particles with a slot for the weaker bond, which joins\n'
                'full groups into units. Preference 1 decides who')
        state['weak'] = panel.slider_float(
            'Weak pull x1000', state['weak'] * 1000, 0.0, 1.0,
            'Pull between everyone nearby; it never fills up. Gathers units into\n'
            'clusters: at 0.05 they still swap members, at 0.2 they only merge') / 1000
        state['room'] = panel.slider_float(
            'Room', state['room'], 0.1, 0.55, 'Space each particle keeps, in average spacings')
        state['slot_jiggle'] = panel.slider_float(
            'Jiggle  [J]', state['slot_jiggle'], 0.0, 0.1,
            'Random kick each step, like temperature. At 0 groups hardly meet;\n'
            'high values break bonds')
        if levels_now:
            panel.text('Typical size: group {:.1f}, unit {:.1f}, cluster {:.1f}'.format(
                *map(slots.typical, levels_now[0])))

    def draw_neighbourhood_options():
        panel.heading('Neighbourhood  [N]')
        state['near'] = panel.checkbox(
            'Show for one particle', state['near'],
            'Click any particle to pick it. Rings: edges of the neighbourhood.\n'
            'Blue lines pull it closer, orange push it away; brighter = stronger.\n'
            'Pulls under 2% of the strongest are not drawn')
        if state['law'] == 'leader':
            state['n_nbr'] = panel.slider(
                'Nearest  [- / =]', state['n_nbr'], 1, 100,
                'How many of the nearest particles each one looks at.\n'
                'The ring grows in empty regions and shrinks in crowded ones')
            state['within'] = panel.slider_float(
                'Within', state['within'], 0.2, solve.NO_LIMIT,
                'Ignore any of them farther than this, in average spacings.\n'
                'All the way right: no limit, the original')
        elif state['law'] == 'bonds':
            state['bond_reach'] = panel.slider_float(
                'Bond reach', state['bond_reach'], 0.35, 1.5,
                'Similar particles closer than this bond firmly, in average spacings')
            state['n_far'] = panel.slider(
                'Nearest beyond  [- / =]', state['n_far'], 1, 100,
                'How many of the nearest beyond the bonds each one looks at\n'
                'to find its leaders')
        elif state['law'] == 'slots':
            state['weak_reach'] = panel.slider_float(
                'Weak reach  [- / =]', state['weak_reach'], 1.0, 5.0,
                'How far the weak pull reaches, in average spacings.\n'
                'Bonds form and hold within 0.6, the inner ring')
        else:
            state['reach'] = panel.slider_float(
                'Reach  [- / =]', state['reach'], 1.0, 20.0,
                'Everyone within this distance is felt, in average spacings,\n'
                'more strongly the closer they are')
        if state['near'] and seen_now:
            s = seen_now[0]
            size = np.linalg.norm(s['pulls'], axis=1)
            far_on = state['law'] == 'leader' and state['far']
            places = 3 * (far_on == 'traces')
            panel.text(f"Particle {state['picked']} sees {len(s['ids']) - 3 * bool(far_on) - places}, out to "
                       f"{s['circles'][0 if far_on else -1]:.1f} spacings"
                       f"{', and 3 places' if places else ', and 3 far leaders' if far_on else ''}. Lines: the "
                       f"{(size > 0.02 * size.max(initial=0)).sum()} that matter most")

    def draw_panel(status):
        if not state['panel']:
            panel.skip()
            return
        if panel.begin('Options  [H] hides'):
            if panel.button('Pause  [Space]' if state['running'] else 'Run  [Space]'):
                state['running'] = not state['running']
            if panel.button('Reset  [R]', 'Back to the random start; keeps your options',
                            same_line=True):
                state['reset'] = True
            state['render_every'] = panel.slider(
                'Steps per frame [Up/Dn]', state['render_every'], 1, 200,
                'Steps between drawn frames: higher runs faster.\n'
                'With the solved step on, about 10 or less stays smooth.', log=True)

            panel.heading('Particles  [X]')
            counts = {c: f'{c:,}' for c in sorted({*COUNTS, n})}
            state['n'] = panel.choice(counts, state['n'], {
                COUNTS[1]: 'Starts again. Lengths are in particle spacings, so this is a\n'
                           'larger piece of the same world, drawn smaller'})
            panel.heading('Law  [F]')
            state['law'] = panel.choice(LAWS, state['law'], LAW_TIPS)
            if state['law'] == 'leader':
                draw_leader_options()
            elif state['law'] == 'slots':
                draw_slot_options()
            else:
                panel.heading('Force')
                if state['law'] in ('electric', 'gravity'):
                    state['average'] = panel.checkbox(
                        'Average directions  [A]', state['average'],
                        'Distances are normalised away, as in the original rule, so near\n'
                        'and far count the same, and each particle moves by the average\n'
                        'direction, weighted by how well it matches each one it sees.\n'
                        'Off: added up, and weaker with distance squared')
                    soft = min(max(state['softness'], SOFTNESS[0]), SOFTNESS[1])
                    state['softness'] = softness_at(panel.slider_float(
                        'Leaders  [L , .]', soft, *SOFTNESS,
                        'Who each particle listens to. Far left: only the one with the\n'
                        'highest value of each preference within reach, as in the original\n'
                        'rule. Far right: everyone. Between: the others are turned down\n'
                        'the further their value is below the highest', log=True,
                        show='one leader' if state['softness'] == 0 else
                        'everyone' if state['softness'] == forces.EVERYONE else '%.3f'))
                state['pull'] = panel.slider_typed(
                    'Pull', state['pull'], 0.0005, 0.2, 10.0,
                    'How far a force moves a particle each step. Without jiggle,\n'
                    'twice the pull is like twice the speed, until most moves reach\n'
                    'the largest step below. Raise both together to go faster', log=True)
                state['max_move'] = panel.slider_typed(
                    'Largest step', state['max_move'], 0.02, 0.5, 2.0,
                    'No particle moves farther than this in one step, in average\n'
                    'spacings. Raising it with Pull speeds things up, but squashes\n'
                    'clumps: 2x is mild, 4x and more is clearly visible', log=True)
                state['room'] = panel.slider_float(
                    'Room', state['room'], 0.1, 0.8,
                    'Space each particle keeps, in average spacings')
                state['jiggle'] = panel.slider_float(
                    'Jiggle  [J]', state['jiggle'], 0.0, 0.1,
                    'Random kick each step, like temperature. In the electric law,\n'
                    'about 0.02 lets clumps trade particles; 0.04 breaks many up')

            draw_neighbourhood_options()
            panel.heading('Right view  [P]')
            state['view'] = panel.choice(
                {'trails': 'Trails', 'closeup': 'Neighbourhood close-up',
                 'prefs': '3D preference space',
                 **({'traces': 'Traces left behind'} if state['law'] == 'leader' and state['far'] == 'traces' else {})},
                state['view'],
                {'trails': 'Where particles have been, fading',
                 'closeup': 'Follows the picked particle. Click another to move to it',
                 'prefs': 'Each particle at its preference vector, coloured by movement.\n'
                          'Drag to rotate',
                 'traces': 'What the people who were at each place stood for, fading.\n'
                           'Brighter where more of them were'})
            if state['view'] == 'prefs':
                state['rotate'] = panel.checkbox('Auto-rotate  [O]', state['rotate'])
            panel.heading('Left view colours  [C]')
            state['color_move'] = panel.choice(
                {False: {'magnet': 'Direction', 'slots': 'Groups or slots'}.get(state['law'], 'Preferences'),
                 True: 'Movement'}, state['color_move'],
                {False: 'Red, green, blue = the three preferences\n(magnets: where each one points)',
                 True: 'Purple = low, yellow = high, by the measure below'})
            if state['law'] == 'leader' and not state['color_move']:
                state['by_crowd'] = panel.checkbox(
                    "By crowd's voice  [T]", state['by_crowd'],
                    'Mixes in the preferences of the nearest, so that each group\n'
                    'shows up in one colour, in the trails too')
            if state['law'] == 'slots' and not state['color_move']:
                state['tint'] = panel.choice(TINTS, state['tint'], {
                    'group': 'One colour per group. White lines: strong bonds, blue: second',
                    'slots': 'Grey 1, blue 2, yellow 3, red 4'})

            if state['view'] == 'prefs' or state['color_move']:
                panel.heading('Movement measure  [M]')
                state['mode'] = panel.choice(
                    dict(enumerate(MODES)), state['mode'],
                    dict(enumerate(('How far it ranges around its average position',
                                    'Range compared with moving straight: 0 = jitters in place',
                                    'Average step length'))))
                stats.window = panel.slider(
                    'Window W  [ [ / ] ]', stats.window, 10, 20000,
                    'Steps the measure looks back over', log=True)

            panel.heading('Status')
            panel.text(status)
        panel.end()
        # ImGui restores the GL state it changes; make sure of ours anyway
        ctx.enable_only(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)

    step_count = 0
    frames, fps, sps = 0, 0.0, 0.0
    t_window, steps_window = time.perf_counter(), 0
    t_last = time.perf_counter()
    lo = hi = 0.0
    recoloured = False
    left, left_tex = None, None                # traces, and their picture

    while not glfw.window_should_close(window):
        glfw.poll_events()
        if state['reset'] or state['n'] != len(pos):
            if state['n'] != len(pos):
                state['picked'], state['zoom'] = None, None
            pos, prefs, colors, angle, kicks, bonded, spacing = begin(state['n'])
            if state['picked'] is None:
                state['picked'] = middle(pos)
            stats.reset(pos)
            step_count, state['reset'], left = 0, False, None
            for _, fbo in (trail, trail2):
                fbo.use()
                ctx.clear(0, 0, 0)

        # Every step updates the movement stats and the trail image (decay
        # into trail2, splat on top, swap); only presenting to the screen is
        # skipped for render_every > 1, so it all looks the same at any speed.
        h = sim.STEP_SIZE * np.sqrt(sim.N / len(pos)) if len(pos) != sim.N else sim.STEP_SIZE
        variant = {k: state[k] for k in ('rule', 'weigh', 'mutual', 'solve', 'tau', 'n_nbr', 'within')}
        who = {k: state[k] for k in (('bond_reach', 'n_far') if state['law'] == 'bonds'
                                     else ('reach', 'average', 'softness'))}
        far_on = state['law'] == 'leader' and state['far']
        far_who = dict(strength=state['trace_strength' if far_on == 'traces' else 'far_strength'],
                       reach=state['far_reach'], apart=state['apart'])
        if far_on != 'traces':
            left = None
            if state['view'] == 'traces':
                state['view'] = 'trails'
        elif left is None:
            left = traces.Traces(prefs)
        remember = dict(lasts=state['lasts'], skip=state['skip'])
        slotted = state['law'] == 'slots'
        fades = {k: state[k] for k in ('weak', 'weak_reach', 'room')}
        if slotted:
            bonded.slots = slots.slot_counts(prefs, state['ones'], state['second'], state['limit'])
        if state['running']:
            for _ in range(state['render_every']):
                if left:
                    new_pos = left.step(pos, prefs, state['crowd'], h=h, **far_who, **remember, **variant)
                elif far_on:
                    new_pos = far.step(pos, prefs, state['crowd'], h=h, **far_who, **variant)
                elif state['law'] == 'leader':
                    new_pos = solve.step(pos, prefs, h=h, **variant)
                elif slotted:
                    new_pos = bonded.step(pos, jiggle=state['slot_jiggle'], rng=kicks, **fades)
                else:
                    new_pos, angle = forces.step(pos, prefs, angle, state['law'], state['pull'],
                                                 state['room'], state['jiggle'], kicks,
                                                 state['max_move'], **who)
                stats.update(pos, new_pos)
                pos = new_pos
                step_count += 1
                vbo_pos.write(pos.astype(np.float32).tobytes())
                trail2[1].use()
                ctx.blend_func = moderngl.ONE, moderngl.ZERO
                trail[0].use(0)
                quad['mode'] = 0
                vao_quad.render(moderngl.TRIANGLE_STRIP)
                ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
                vao_splat.render(moderngl.POINTS, vertices=len(pos))
                trail, trail2 = trail2, trail

        magnets = state['law'] == 'magnet'
        levels_now[:] = [bonded.levels(pos)] if slotted else []
        shown = colors
        if magnets:
            shown = angle_colors(angle)        # colour = direction
        elif slotted and state['tint'] == 'slots':
            shown = SLOT_COLORS[np.minimum(bonded.slots[0], 4) - 1]
        elif slotted:
            shown = label_colors(levels_now[0][list(TINTS).index(state['tint'])])
        elif state['law'] == 'leader' and state['by_crowd']:
            voice = far.voices(pos, prefs, True, state['n_nbr'], state['within'])[:, :3]
            shown = np.clip(0.5 + 0.8 * voice, 0.05, 1).astype(np.float32)
        if shown is not colors or recoloured:  # or back again
            vbo_col.write(shown.tobytes())
            recoloured = shown is not colors

        mode = MODES[state['mode']]
        if state['view'] == 'prefs' or state['color_move']:
            move_col, lo, hi = colors_for(stats.value(mode), mode)
            vbo_move.write(move_col.tobytes())

        now = time.perf_counter()
        if state['rotate'] and state['drag'] is None:
            state['yaw'] += np.radians(12) * (now - t_last)
        t_last = now

        seen_now.clear()
        if state['near'] or state['view'] == 'closeup':
            i = state['picked']
            if left:                           # the places come later: see below
                far_who['reach'] = max(state['apart'], 1e-6)
            heard = dict(far_who, voice=far.voices(pos, prefs, state['crowd'], state['n_nbr'],
                                                   state['within'])) if far_on else None
            seen = bonded.look(pos, i, **fades) if slotted else look(
                pos, prefs, angle, i, state['law'], h=h, far=heard,
                **{k: state[k] for k in ('rule', 'weigh', 'tau', 'n_nbr', 'within', 'pull',
                                         'room', 'reach', 'bond_reach', 'n_far', 'average', 'softness')})
            if left:
                seen = left.look(seen, pos, i, heard['voice'], far_who['strength'], h, state['weigh'],
                                 state['far_reach'], loudest=state['rule'] == 'loudest',
                                 apart=state['apart'], skip=state['skip'])
            seen_now.append(seen)
            verts, n_lines, n_marks = overlay(seen, shown, i, spacing)
            vbo_over.write(verts.tobytes())
            flags = np.zeros(len(pos), 'f4')
            flags[seen['ids']] = flags[i] = 1
            vbo_seen.write(flags.tobytes())
            zoom = 0.85 / (max(seen['circles'][-1], 2 * forces.ROOM) * spacing)
            old = state['zoom'] or zoom        # glide, so it does not flicker
            state['zoom'] = old * (zoom / old) ** 0.15

        def draw_overlay(origin, scale, size):
            for prog in (prog_lines, prog_dots):
                prog['origin'].value, prog['scale'].value = tuple(origin), scale
                prog['size'].value = size
            vao_lines.render(moderngl.LINES, vertices=n_lines)
            vao_marks.render(moderngl.POINTS, vertices=n_marks, first=n_lines)

        def draw_bonds(verts, origin, scale):
            if len(verts):
                vbo_bonds.write(verts.tobytes())
                prog_lines['origin'].value, prog_lines['scale'].value = origin, scale
                vao_bonds.render(moderngl.LINES, vertices=len(verts))

        # Screen: particles left; trails, close-up or 3D preference space right
        ctx.screen.use()
        ctx.viewport = (0, 0, fb_w, fb_h)
        ctx.clear(0, 0, 0)
        ctx.viewport = (panel_w, 0, view_w, fb_h)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        (vao_dots_move if state['color_move'] else vao_dots).render(moderngl.POINTS, vertices=len(pos))
        if slotted:
            draw_bonds(bond_lines(pos, bonded), (-1.0, -1.0), 2.0)
        if state['near']:
            at, edge = pos[i] % 1.0, seen['circles'][-1] * spacing
            for sx in (-1, 0, 1):              # again where it wraps round the edge
                for sy in (-1, 0, 1):
                    x, y = at[0] + sx, at[1] + sy
                    if -edge < x < 1 + edge and -edge < y < 1 + edge:
                        draw_overlay((2 * x - 1, 2 * y - 1), 2.0, 2.5 * retina)
        ctx.viewport = (panel_w + view_w, 0, view_w, fb_h)
        ctx.blend_func = moderngl.ONE, moderngl.ZERO
        if state['view'] == 'prefs':
            mvp = camera(state['yaw'], state['pitch'], view_w / fb_h).tobytes()
            prog_3d['mvp'].write(mvp)
            prog_line['mvp'].write(mvp)
            ctx.enable(moderngl.DEPTH_TEST)
            vao_axes.render(moderngl.LINES)
            vao_pref.render(moderngl.POINTS, vertices=len(pos))
            ctx.disable(moderngl.DEPTH_TEST)
            vbo_label.write(label_quads(labels, np.frombuffer(mvp, 'f4').reshape(4, 4),
                                        cell_w, cell_h, view_w, fb_h).tobytes())
            label_tex.use(1)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            vao_label.render(moderngl.TRIANGLES)
        elif state['view'] == 'closeup':
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            size = 7 * retina
            if state['law'] != 'leader':       # drawn at the room each one keeps
                size = float(np.clip(state['room'] * spacing * state['zoom'] * fb_h / 2,
                                     3 * retina, 60 * retina))
            prog_close['centre'].value = tuple(pos[i] % 1.0)
            prog_close['zoom'].value, prog_close['size'].value = state['zoom'], size
            draw_overlay((0.0, 0.0), state['zoom'], 0.4 * size)
            (vao_close_move if state['color_move'] else vao_close).render(moderngl.POINTS, vertices=len(pos))
            if slotted:
                draw_bonds(bond_lines(pos, bonded, pos[i] % 1.0), (0.0, 0.0), state['zoom'])
            vao_marks.render(moderngl.POINTS, vertices=1, first=n_lines + n_marks - 1)
        elif state['view'] == 'traces':
            if left_tex is None or left_tex.width != left.m:
                left_tex = ctx.texture((left.m, left.m), 3, dtype='f4')
            left_tex.write(left.picture().tobytes())
            left_tex.use(0)
            quad['mode'] = 1
            vao_quad.render(moderngl.TRIANGLE_STRIP)
        else:
            trail[0].use(0)
            quad['mode'] = 1
            vao_quad.render(moderngl.TRIANGLE_STRIP)
        ctx.viewport = (0, 0, fb_w, fb_h)
        info = f'Step {step_count}   {sps:.0f} steps/s   {fps:.0f} FPS'
        if state['view'] == 'prefs' or state['color_move']:
            info += f'\n{mode}: purple {lo:.3g} .. yellow {hi:.3g}'
        draw_panel(info)
        glfw.swap_buffers(window)

        frames += 1
        if now - t_window >= 1.0:
            fps = frames / (now - t_window)
            sps = max(0, step_count - steps_window) / (now - t_window)
            frames, t_window, steps_window = 0, now, step_count
        status = "running" if state['running'] else "paused"
        rule = (solve.describe(**variant) if state['law'] == 'leader' else
                f"{LAWS[state['law']]}, jiggle {state['slot_jiggle' if slotted else 'jiggle']:.3g}")
        if far_on:
            name = f"traces for {state['lasts']} steps" if left else 'far leaders'
            rule += f", {name} x{far_who['strength']:.2g}" + (' for the crowd' if state['crowd'] else '')
        if state['average'] and state['law'] in ('electric', 'gravity'):
            rule += ', averaged directions'
        if state['softness'] < forces.EVERYONE and state['law'] in ('electric', 'gravity'):
            rule += f", leaders {state['softness']:.2g} soft" if state['softness'] else ', one leader each'
        title = (f"sim_minimal [{status}]  {rule}  {len(pos):,} particles  step {step_count}  "
                 f"render every {state['render_every']}  "
                 f"FPS {fps:.0f}  steps/s {sps:.0f}")
        if state['view'] == 'prefs' or state['color_move']:
            title += (f"  |  colour: {mode}, W={stats.window}, "
                      f"purple {lo:.3g} .. yellow {hi:.3g}")
        glfw.set_window_title(window, title)

    panel.close()
    glfw.terminate()


if __name__ == '__main__':
    main()
