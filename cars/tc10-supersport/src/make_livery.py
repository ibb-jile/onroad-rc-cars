"""Generates the decal atlas of the supersport coupe (livery, numbers, lights, grille mask) and the window mask.

Run (Python 3 with Pillow and NumPy, e.g. in a venv):  python3 make_livery.py <package dir> [output dir] [font file]
  e.g. python3 make_livery.py ..
Reads <package dir>/car.json, the body model <package dir>/<models.body> (body.glb), and the class file
<package dir>/../../classes/<class>.json (projection window of the livery and atlas size). Writes the files under the
names from the manifest (liveries/default.png, windows.png, numbers.png) into the package dir, or into the output dir
when one is given (the liveries/ subfolder is created). The positions of the number tiles that the generator computes
are compared with car.json; on a mismatch the script exits with an error that says what to fix.
Font: Inter (SIL OFL). By default the copy bundled with this repository is used: tools/fonts/Inter.woff2, located
relative to this script (<script dir>/../../../tools/fonts/Inter.woff2).
Coordinates are in meters on the body, as in make_body.py: X right, Y forward, Z up (Blender axes; the glTF export
converts them to the axes of the standard, see SPEC.md section 2).

Atlas (livery_atlas, currently 2048 x 2560 px), 4876 px per meter (0.205 mm/px), transparent = paint color
(SPEC.md 6.1). The loader projects it onto the body by the interpolated normal (SPEC.md 6.2); the projection window is
the livery_box of the class:
  rows    0- 512  left side   (u from the nose backward 0.42 m from y = +0.09, height 0-0.105 m above the ground)
  rows  512-1024  right side  (same u, text mirrored so that it reads correctly on the car)
  rows 1024-2048  top         (u from the nose backward, v from the right side to the left 0.21 m)
  rows 2048-2560  front (left, the left side of the car on the right) and rear (right), 0.21 x 0.105 m
The nose of this body is lower and more raked than the standard assumes: most of it is painted from the top region and
only the steep lip from the front region, and the rainbow, the grille, and the lights cross those seams. The script
therefore first finds out, for every pixel of the five views, which point of the outer surface of body.glb the loader
paints from it (the same rules as SPEC.md 6.2 and 6.5, per fragment), and draws the livery as a function of that
point: the rainbow is a function of the position on the car, and every sticker is drawn flat in one of four planes
(side, top, front, rear) and sampled at the surface points, so it continues across a seam without a step.
The race number tiles are described in SPEC.md 6.3 and the window mask in SPEC.md 6.4 (the window mask is drawn in the
top plane from the cabin curves of make_body.py). The livery is an original design; it shows no real brand, no real
sponsor, and no real racing team.
"""
import sys, os, json, math, struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import PIL.ImageFilter as F

PKG = sys.argv[1]
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else PKG
FONT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools', 'fonts', 'Inter.woff2')
MANIFEST = json.load(open(os.path.join(PKG, 'car.json'), encoding='utf-8'))
CLASS = json.load(open(os.path.join(PKG, '..', '..', 'classes', MANIFEST['class'] + '.json'), encoding='utf-8'))
BOX = CLASS['livery_box']
BOX_FRONT, BOX_LEN, BOX_W, BOX_H = BOX['front'], BOX['length'], BOX['width'], BOX['height']   # projection window of the livery [m]
ATLAS_W, ATLAS_H = CLASS['livery_atlas']
GROUND = CLASS['ground']
LIVERY = MANIFEST['liveries'][0]
NOSE, TAIL = 0.0715, -0.317      # front face of the painted nose and the tail (make_body.py)
BODY_PATH = os.path.join(PKG, MANIFEST['models']['body'])
def out_path(rel):
    p = os.path.join(OUTDIR, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
K = 2048 / BOX_LEN              # px per meter of the atlas (4876.19: 0.205 mm per pixel in every view)
SS = 3                          # supersampling for smooth edges
WHITE, BLACK, GREY, DARK = (240, 240, 242), (10, 10, 12), (120, 124, 130), (38, 40, 44)
RED, ORANGE = (226, 32, 34), (255, 140, 25)
NUMBER = '1'                    # the default number printed in the atlas

# ---------------------------------------------------------------------------------------------------------------------
# Geometry of the finished shell: where on the body every pixel of the atlas lands
# ---------------------------------------------------------------------------------------------------------------------
def read_shell(path):
    """Positions (Blender axes: X right, Y forward, Z up), normals, and the triangles of the painted shell (the node 'Shell')."""
    b = open(path, 'rb').read()
    jl, _ = struct.unpack('<II', b[12:20])
    js = json.loads(b[20:20 + jl])
    off = 20 + jl
    bl, _ = struct.unpack('<II', b[off:off + 8])
    blob = b[off + 8: off + 8 + bl]
    def acc(i):
        a = js['accessors'][i]; bv = js['bufferViews'][a['bufferView']]
        n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]
        dt = {5126: '<f4', 5123: '<u2', 5125: '<u4'}[a['componentType']]
        arr = np.frombuffer(blob, dtype=dt, count=a['count'] * n, offset=bv.get('byteOffset', 0) + a.get('byteOffset', 0))
        return arr.reshape(-1, n) if n > 1 else arr
    V, N, T = [], [], []
    for nd in js['nodes']:
        if nd.get('name') != 'Shell': continue
        for p in js['meshes'][nd['mesh']]['primitives']:
            pos, nor = acc(p['attributes']['POSITION']).astype(np.float64), acc(p['attributes']['NORMAL']).astype(np.float64)
            T.append(acc(p['indices']).astype(np.int64).reshape(-1, 3) + sum(len(v) for v in V))
            V.append(np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], axis=1)); N.append(np.stack([nor[:, 0], -nor[:, 2], nor[:, 1]], axis=1))
    return np.concatenate(V), np.concatenate(N), np.concatenate(T)

VIEWS = {   # name: (x0, y0, w, h) in the atlas
    'left': (0, 0, 2048, 512), 'right': (0, 512, 2048, 512), 'top': (0, 1024, 2048, 1024),
    'front': (0, 2048, 1024, 512), 'rear': (1024, 2048, 1024, 512)}
SHELL_CENTER = MANIFEST['shell_center']

def view_of(n):
    """The view that SPEC.md 6.2 picks for the unit normals n (N x 3, Blender axes), as an index into VIEW_NAMES."""
    v = np.where(n[:, 2] > 0.55, 2, np.where(n[:, 1] > 0.5, 3, np.where(n[:, 1] < -0.5, 4, np.where(n[:, 0] > 0, 1, 0))))
    return v
VIEW_NAMES = ['left', 'right', 'top', 'front', 'rear']

def surface_maps(path):
    """For every pixel of every view: the point of the outer surface of the shell that the loader paints from it (nan where
    there is none). The loader decides the view per fragment from the interpolated normal, so this does as well."""
    V, N, T = read_shell(path)
    cx, cy, cz = SHELL_CENTER
    maps = {k: np.full((h, w, 3), np.nan) for k, (_, _, w, h) in VIEWS.items()}
    depth = {k: np.full((h, w), -1e9) for k, (_, _, w, h) in VIEWS.items()}
    S = lambda y: np.clip((BOX_FRONT - y) / BOX_LEN, 0.001, 0.999)
    Hh = lambda z: np.clip(1 - (z - GROUND) / BOX_H, 0.002, 0.998)
    A = lambda x: np.clip((BOX_W / 2 - x) / BOX_W, 0.001, 0.999)
    def uv(name, P):
        if name in ('left', 'right'): return np.stack([2048 * S(P[:, 1]), 512 * Hh(P[:, 2])], 1)
        if name == 'top': return np.stack([2048 * S(P[:, 1]), 1024 * A(P[:, 0])], 1)
        if name == 'front': return np.stack([1024 * A(P[:, 0]), 512 * Hh(P[:, 2])], 1)
        return np.stack([1024 * (1 - A(P[:, 0])), 512 * Hh(P[:, 2])], 1)
    dep = {'left': lambda P: -P[..., 0], 'right': lambda P: P[..., 0], 'top': lambda P: P[..., 2],
           'front': lambda P: P[..., 1], 'rear': lambda P: -P[..., 1]}
    vv = view_of(N)
    for i in range(len(T)):
        tri = T[i]; P = V[tri]; Nn = N[tri]
        cand = sorted(set(vv[tri].tolist()))
        if len(cand) > 1: cand = range(5)      # a triangle that straddles two views: test every view per fragment
        for k in cand:
            name = VIEW_NAMES[k]
            q = uv(name, P)
            w, h = VIEWS[name][2], VIEWS[name][3]
            x0, x1 = int(max(0, np.floor(q[:, 0].min()))), int(min(w - 1, np.ceil(q[:, 0].max())))
            y0, y1 = int(max(0, np.floor(q[:, 1].min()))), int(min(h - 1, np.ceil(q[:, 1].max())))
            if x1 < x0 or y1 < y0: continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (q[0, 1] - q[2, 1])
            if abs(d) < 1e-9: continue
            l0 = ((q[1, 1] - q[2, 1]) * (xs - q[2, 0]) + (q[2, 0] - q[1, 0]) * (ys - q[2, 1])) / d
            l1 = ((q[2, 1] - q[0, 1]) * (xs - q[2, 0]) + (q[0, 0] - q[2, 0]) * (ys - q[2, 1])) / d
            l2 = 1 - l0 - l1
            m = (l0 >= -0.03) & (l1 >= -0.03) & (l2 >= -0.03)
            if not m.any(): continue
            pos = l0[..., None] * P[0] + l1[..., None] * P[1] + l2[..., None] * P[2]
            nor = l0[..., None] * Nn[0] + l1[..., None] * Nn[1] + l2[..., None] * Nn[2]
            nor /= np.maximum(np.linalg.norm(nor, axis=-1, keepdims=True), 1e-12)
            f = view_of(nor.reshape(-1, 3)).reshape(nor.shape[:2])
            # faces that look into the shell are inside (SPEC.md 6.5): dark, no livery
            inside = (nor[..., 0] * (pos[..., 0] - cx) + nor[..., 2] * (pos[..., 2] - cy) - nor[..., 1] * 0.3 * (-pos[..., 1] - cz)) < 0
            m &= (f == k) & ~inside
            dp = dep[name](pos)
            sub, ds = maps[name][y0:y1 + 1, x0:x1 + 1], depth[name][y0:y1 + 1, x0:x1 + 1]
            u = m & (dp > ds)
            sub[u] = pos[u]; ds[u] = dp[u]
    covered = {name: np.isfinite(a[..., 0]) for name, a in maps.items()}
    for name, a in maps.items():          # fill the gaps near the surface so that filtering at the edges of a view sees plausible positions
        for _ in range(10):
            ok = np.isfinite(a[..., 0])
            if ok.all(): break
            acc, cnt = np.zeros_like(a), np.zeros(a.shape[:2])
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                sh = np.roll(a, (dy, dx), (0, 1)); so = np.roll(ok, (dy, dx), (0, 1))
                acc += np.where(so[..., None], sh, 0); cnt += so
            fill = (~ok) & (cnt > 0)
            a[fill] = acc[fill] / cnt[fill][:, None]
        a[~np.isfinite(a[..., 0])] = (0.0, 0.5, 0.5)      # far from the car: no sticker lands here
    return maps, covered

# ---------------------------------------------------------------------------------------------------------------------
# Drawing: flat canvases in meters (one per plane), text, and sampling of a canvas at the surface points
# ---------------------------------------------------------------------------------------------------------------------
def font(size_px, weight=b'Black'):
    f = ImageFont.truetype(FONT, max(1, int(round(size_px))))
    try: f.set_variation_by_name(weight)
    except Exception: pass
    return f

class Art:
    """Canvas in meters: u to the right, v up from the bottom edge. mirror=True draws a right-side view: the positions
    stay where they are in the atlas, but glyphs come out mirrored (the right-side region of the atlas is mirrored)."""
    def __init__(self, w_m, h_m, mirror=False):
        self.w, self.h, self.mirror = w_m, h_m, mirror
        self.im = Image.new('RGBA', (round(w_m * K) * SS, round(h_m * K) * SS), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
        self.inks = []             # (name, x, y, alpha mask at SS scale) of every piece of text, for the seam check
    def px(self, p):
        u = self.w - p[0] if self.mirror else p[0]
        return (u * K * SS, (self.h - p[1]) * K * SS)
    def poly(self, pts, col):
        self.d.polygon([self.px(p) for p in pts], fill=col + (255,) if len(col) == 3 else col)
    def rrect(self, c, w, h, r, col, n=8):
        """Rounded rectangle centered at c (width w along u, height h along v), corner radius r."""
        pts = []
        for cx_, cy_, a0 in ((c[0] + w / 2 - r, c[1] + h / 2 - r, 0), (c[0] - w / 2 + r, c[1] + h / 2 - r, 90),
                             (c[0] - w / 2 + r, c[1] - h / 2 + r, 180), (c[0] + w / 2 - r, c[1] - h / 2 + r, 270)):
            for k in range(n + 1):
                a = math.radians(a0 + 90 * k / n)
                pts.append((cx_ + r * math.cos(a), cy_ + r * math.sin(a)))
        self.poly(pts, col)
    def label(self, c, s, cap_m, col, weight=b'Black', width_m=None, tracking=0.0, italic=0.0, angle=0.0):
        """Text centered at c with the given cap height; width_m stretches or squeezes it to an exact length, tracking is the
        extra letter space in em; italic slants to the right, angle rotates counterclockwise (degrees). Always readable."""
        self.paste(text_image(s, cap_m, col, weight, width_m, tracking), c, italic, angle, name=s)
    def paste(self, tmp, c, italic=0.0, angle=0.0, name='text'):
        if italic:       # slant to the right around the middle of the line
            H = tmp.size[1]; wadd = int(italic * H)
            tmp = tmp.transform((tmp.size[0] + wadd, H), Image.AFFINE, (1, italic, -wadd / 2 - italic * H / 2, 0, 1, 0), Image.BICUBIC)
        if angle:
            tmp = tmp.rotate(angle, expand=True, resample=Image.BICUBIC)
        x, y = self.px(c)
        pos = (int(round(x - tmp.size[0] / 2)), int(round(y - tmp.size[1] / 2)))
        self.im.alpha_composite(tmp, pos)
        self.inks.append((name, pos[0], pos[1], tmp.getchannel('A')))
    def ink_masks(self):
        """(name, left, top, mask) of every piece of text at the atlas scale (pixels of the plane)."""
        out = []
        for name, x, y, m in self.inks:
            out.append((name, x // SS, y // SS, m.resize((m.size[0] // SS + 1, m.size[1] // SS + 1), Image.BOX)))
        return out
    def done(self):
        im = self.im.resize((self.im.size[0] // SS, self.im.size[1] // SS), Image.LANCZOS)
        return im.transpose(Image.FLIP_LEFT_RIGHT) if self.mirror else im

def text_image(s, cap_m, col, weight=b'Black', width_m=None, tracking=0.0):
    """Ink of a text line at SS times the atlas scale, cropped to the ink; the glyph height of a capital is cap_m."""
    size = cap_m / 0.727 * K * SS            # Inter: capital height 0.727 em
    f = font(size, weight)
    adv = []
    x = 0.0
    for ch in s:
        adv.append(x)
        x += f.getlength(ch) + tracking * size
    total = x - tracking * size
    l, t, r, b = f.getbbox('H')
    pad = int(size * 0.3)
    tmp = Image.new('RGBA', (int(total) + 2 * pad + int(size), int(b - t) + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    for ch, ax in zip(s, adv):
        d.text((pad + ax, pad - t), ch, font=f, fill=col + (255,))
    bb = tmp.getbbox()
    tmp = tmp.crop((bb[0], pad, bb[2], tmp.size[1] - pad))
    if width_m:
        tmp = tmp.resize((max(1, int(round(width_m * K * SS))), tmp.size[1]), Image.LANCZOS)
    return tmp

def line_image(parts, cap_m, gap_m, weight=b'Black', width_m=None):
    """Several (text, color) parts on one line (a gap between them), as one ink image."""
    ims = [text_image(s, cap_m, col, weight) for s, col in parts]
    gap = int(round(gap_m * K * SS))
    tot = sum(i.size[0] for i in ims) + gap * (len(ims) - 1)
    out = Image.new('RGBA', (tot, ims[0].size[1]), (0, 0, 0, 0))
    x = 0
    for i in ims:
        out.alpha_composite(i, (x, 0)); x += i.size[0] + gap
    if width_m:
        out = out.resize((int(round(width_m * K * SS)), out.size[1]), Image.LANCZOS)
    return out

class Plane:
    """One of the four flat canvases the stickers are drawn in (the same layout as a view of the atlas). uv(P) gives the
    canvas coordinates (u right, v up, meters) of the body points P (N x 3, model coordinates)."""
    def __init__(self, name, w_m, h_m, uv):
        self.name, self.w, self.h, self.uv = name, w_m, h_m, uv
    def art(self, mirror=False): return Art(self.w, self.h, mirror)
SIDE = Plane('side', BOX_LEN, BOX_H, lambda P: (BOX_FRONT - P[..., 1], P[..., 2] - GROUND))
TOP = Plane('top', BOX_LEN, BOX_W, lambda P: (BOX_FRONT - P[..., 1], BOX_W / 2 + P[..., 0]))
FRONT = Plane('front', BOX_W, BOX_H, lambda P: (BOX_W / 2 - P[..., 0], P[..., 2] - GROUND))
REAR = Plane('rear', BOX_W, BOX_H, lambda P: (BOX_W / 2 + P[..., 0], P[..., 2] - GROUND))
def p_side(y, z): return (BOX_FRONT - y, z - GROUND)         # model coordinates -> canvas coordinates
def p_top(x, y): return (BOX_FRONT - y, BOX_W / 2 + x)
def p_front(x, z): return (BOX_W / 2 - x, z - GROUND)
def p_rear(x, z): return (BOX_W / 2 + x, z - GROUND)

def sample(img, cx, cy):
    """Bilinear sample of a premultiplied float image (h x w x C) at the pixel coordinates cx, cy (pixel centers at +0.5);
    zero outside."""
    h, w = img.shape[:2]
    fx, fy = cx - 0.5, cy - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = (fx - x0)[..., None], (fy - y0)[..., None]
    def at(xx, yy):
        ok = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h))[..., None]
        return np.where(ok, img[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0.0)
    return (at(x0, y0) * (1 - tx) * (1 - ty) + at(x0 + 1, y0) * tx * (1 - ty) + at(x0, y0 + 1) * (1 - tx) * ty + at(x0 + 1, y0 + 1) * tx * ty)

def premult(im):
    a = np.asarray(im.convert('RGBA'), dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    return a

def pyramid_fill(img, known):
    """Colors for the pixels that are not known: the average of the nearest known ones (coarse blocks), so that the
    coarse mip levels of the atlas do not drift toward a color that is not on the body. img: h x w x 3."""
    h, w = known.shape
    n = 1
    while n < max(h, w): n *= 2
    col = np.zeros((n, n, 3)); cnt = np.zeros((n, n))
    col[:h, :w] = img * known[..., None]; cnt[:h, :w] = known
    out = np.zeros((n, n, 3)); out[:h, :w] = img
    filled = np.zeros((n, n), bool); filled[:h, :w] = known
    size, step = n, 1
    while size > 1 and not filled[:h, :w].all():
        col = col.reshape(size // 2, 2, size // 2, 2, 3).sum(axis=(1, 3)); cnt = cnt.reshape(size // 2, 2, size // 2, 2).sum(axis=(1, 3))
        size //= 2; step *= 2
        avg = np.where(cnt[..., None] > 0, col / np.maximum(cnt, 1)[..., None], 0)
        up = np.repeat(np.repeat(avg, step, 0), step, 1); upc = np.repeat(np.repeat(cnt > 0, step, 0), step, 1)
        take = ~filled & upc
        out[take] = up[take]; filled |= take
    return out[:h, :w]

# ---------------------------------------------------------------------------------------------------------------------
# Curves of the body (copied from make_body.py: the cabin) and of the livery
# ---------------------------------------------------------------------------------------------------------------------
import bisect
def curve(pts):
    """Smooth curve without overshoot (monotone cubic) through the points (a, value) -> function of a."""
    pts = sorted(pts)
    ys, vs = [p[0] for p in pts], [p[1] for p in pts]
    d = [(vs[i + 1] - vs[i]) / (ys[i + 1] - ys[i]) for i in range(len(pts) - 1)]
    m = [d[0]] + [0.0] * (len(pts) - 2) + [d[-1]]
    for i in range(1, len(pts) - 1):
        if d[i - 1] * d[i] > 0:
            h0, h1 = ys[i] - ys[i - 1], ys[i + 1] - ys[i]
            w1, w2 = 2 * h1 + h0, h1 + 2 * h0
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    def f(y):
        if y <= ys[0]: return vs[0]
        if y >= ys[-1]: return vs[-1]
        i = bisect.bisect_right(ys, y) - 1
        h = ys[i + 1] - ys[i]; t = (y - ys[i]) / h
        return ((2 * t ** 3 - 3 * t ** 2 + 1) * vs[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i]
                + (-2 * t ** 3 + 3 * t ** 2) * vs[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1])
    return f

def tabulate(f, lo, hi, n=4001):
    """Vectorized version of a curve (linear interpolation of a fine table)."""
    xs = np.linspace(lo, hi, n)
    ys = np.array([f(float(x)) for x in xs])
    return lambda a: np.interp(a, xs, ys)

def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)

# the cabin, copied from make_body.py: beltline and roof height, bottom of the windows and the roof edge (half widths)
H_SHOULDER = curve([(TAIL, 0.0480), (-0.314, 0.0510), (-0.308, 0.0575), (-0.300, 0.0630), (-0.285, 0.0750),
                    (-0.240, 0.0752), (-0.215, 0.0750), (-0.200, 0.0744), (-0.180, 0.0734), (-0.160, 0.0720),
                    (-0.140, 0.0708), (-0.120, 0.0703), (-0.100, 0.0707), (-0.080, 0.0713), (-0.060, 0.0720),
                    (-0.040, 0.0738), (-0.030, 0.0752), (-0.014, 0.0750), (0.0015, 0.0745), (0.0167, 0.0728),
                    (0.0319, 0.0680), (0.0395, 0.0624), (0.0471, 0.0567), (0.0523, 0.0520), (0.057, 0.0455),
                    (0.064, 0.0335), (NOSE, 0.0215)])
H_CENTER = curve([(TAIL, 0.0475), (-0.314, 0.0500), (-0.308, 0.0565), (-0.300, 0.0620), (-0.285, 0.0740),
                  (-0.255, 0.0745), (-0.236, 0.0764), (-0.220, 0.0788), (-0.200, 0.0858), (-0.180, 0.0943),
                  (-0.160, 0.1012), (-0.140, 0.1072), (-0.120, 0.1103), (-0.097, 0.1052), (-0.075, 0.0978),
                  (-0.052, 0.0892), (-0.029, 0.0793), (-0.010, 0.0740), (0.0167, 0.0720), (0.0319, 0.0705),
                  (0.0395, 0.0665), (0.0471, 0.0612), (0.0523, 0.0564), (0.057, 0.0507), (0.064, 0.0385),
                  (NOSE, 0.0225)])                                          # hood, windshield, roof, deck, tail
CAB_BASE_OLD = curve([(-0.25, 0.0495), (-0.215, 0.058), (-0.17, 0.0675), (-0.12, 0.0725), (-0.07, 0.0720),
                  (-0.03, 0.0625), (0.0, 0.0555), (0.014, 0.0505)])         # bottom of the windows (half width)
CAB_ROOF = curve([(-0.25, 0.0285), (-0.22, 0.0345), (-0.17, 0.0445), (-0.12, 0.0495), (-0.07, 0.0505),
                  (-0.03, 0.0500), (0.0, 0.0440), (0.014, 0.040)])

SIDE_GLASS = math.tan(math.radians(23.0))    # side windows lean 23 degrees from the vertical

def CAB_BASE(y):         # half width at the bottom of the side windows: the glass is as steep as SIDE_GLASS says
    dz = max(0.014, H_CENTER(y) - 0.008 - (H_SHOULDER(y) + 0.002))
    new = CAB_ROOF(y) + 0.0045 + SIDE_GLASS * dz
    t = smoothstep(-0.020, -0.070, y)                  # the windshield keeps its old width
    return CAB_BASE_OLD(y) + t * (new - CAB_BASE_OLD(y))

# the rainbow: a function of the position on the car. t = distance from the center P0 on the tail (low points count more)
RAINBOW_CENTER = (0.0, -0.300, 0.030)
RAINBOW = [(0.000, (25, 105, 190)), (0.040, (30, 140, 130)), (0.060, (75, 185, 45)), (0.095, (240, 220, 30)),
           (0.125, (250, 130, 22)), (0.150, (228, 32, 32)), (0.215, (228, 32, 32)), (0.245, (255, 25, 135))]
LENGTH_WEIGHT = 1.25            # distances along the car count a bit more than across it
# border of the rainbow: on the sides along the height z -> y (behind the front arch, rising toward the rear, ends at the
# shoulder); seen from above along the half width |x| -> y (around the foot of the C pillar, behind the rear window)
SIDE_BORDER = tabulate(curve([(-0.0235, -0.0285), (-0.011, -0.037), (-0.004, -0.075), (0.008, -0.120), (0.025, -0.166),
                              (0.034, -0.196), (0.0385, -0.211)]), -0.05, 0.0385)
PLAN_BORDER = tabulate(curve([(0.0, -0.243), (0.03, -0.240), (0.06, -0.225), (0.081, -0.2125), (0.09, -0.211), (0.12, -0.211)]), 0.0, 0.12)
SHOULDER_Z = 0.0385              # above this height the border of a side view follows the plan curve

def rainbow_color(P):
    d = np.sqrt((P[..., 0] - RAINBOW_CENTER[0]) ** 2 + (LENGTH_WEIGHT * (P[..., 1] - RAINBOW_CENTER[1])) ** 2 + (P[..., 2] - RAINBOW_CENTER[2]) ** 2)
    t = d + 2.5 * np.maximum(0.0, -0.002 - P[..., 2])
    ts = [s[0] for s in RAINBOW]
    return np.stack([np.interp(t, ts, [s[1][c] for s in RAINBOW]) for c in range(3)], axis=-1)

def rainbow_mask(view, P):
    """1 where the surface point wears the rainbow, 0 where it is white (hard edge; softened by the caller)."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    if view == 'rear': return np.ones(y.shape)
    if view == 'front': return np.zeros(y.shape)
    plan = y < PLAN_BORDER(np.abs(x))
    if view == 'top': return plan.astype(float)
    side = y < SIDE_BORDER(np.minimum(z, SHOULDER_Z))
    return np.where(z < SHOULDER_Z, side, plan).astype(float)

# ---------------------------------------------------------------------------------------------------------------------
# The livery
# ---------------------------------------------------------------------------------------------------------------------
MAPS, COVERED = surface_maps(BODY_PATH)
RGB = {k: np.empty((h, w, 3)) for k, (_, _, w, h) in VIEWS.items()}      # color of every pixel of every view
HOLE = {k: np.zeros((h, w)) for k, (_, _, w, h) in VIEWS.items()}        # 1 where the atlas stays transparent (paint color)
for k in RGB: RGB[k][:] = WHITE                                          # opaque white everywhere: the body is white
def soft(mask):
    """Hard 0/1 mask -> mask with 1 px smooth edge."""
    im = Image.fromarray((mask * 255).astype(np.uint8)).filter(F.GaussianBlur(0.7))
    return np.asarray(im, dtype=np.float64) / 255.0
for k in RGB:
    m = soft(rainbow_mask(k, MAPS[k]))[..., None]
    RGB[k] = RGB[k] * (1 - m) + rainbow_color(MAPS[k]) * m

def stamp(plane, img, views, gate=None, hole=None):
    """Lays a full-plane picture (RGBA, atlas scale) over the views: every pixel of a view takes the picture at the
    plane coordinates of its surface point. hole: a full-plane L picture marking pixels that become transparent."""
    arr = premult(img)
    H, W = arr.shape[:2]
    bb = img.getbbox() if hole is None else None
    harr = None if hole is None else np.asarray(hole, dtype=np.float32)[..., None] / 255.0
    for k in views:
        P = MAPS[k]
        u, v = plane.uv(P)
        cx, cy = u * K, (plane.h - v) * K
        ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        if gate is not None: ok &= gate(P)
        if bb is not None: ok &= (cx >= bb[0] - 1) & (cx <= bb[2] + 1) & (cy >= bb[1] - 1) & (cy <= bb[3] + 1)
        idx = np.nonzero(ok)
        if len(idx[0]) == 0: continue
        s = sample(arr, cx[idx], cy[idx])
        a = s[:, 3:4]
        RGB[k][idx] = s[:, :3] * 255.0 + RGB[k][idx] * (1 - a)
        if harr is not None:
            HOLE[k][idx] = np.maximum(HOLE[k][idx], sample(harr, cx[idx], cy[idx])[:, 0])

NOSE_Y = 0.035                  # the front-plane stickers belong to the nose (y above this)
TAIL_Y = -0.28                  # the rear-plane stickers belong to the tail
GATES = {'side': None, 'top': lambda P: P[..., 2] > -0.005, 'front': lambda P: P[..., 1] > NOSE_Y, 'rear': lambda P: P[..., 1] < TAIL_Y}
PLANE_VIEWS = {'side': ['left'], 'top': ['top', 'front'], 'front': ['top', 'front'], 'rear': ['rear']}

def check_single_view(plane, art, what):
    """Texts and plates must not cross a seam between two views (SPEC.md 6.2): the pixels of the atlas under the ink of every
    piece of text must belong to one view only. Exits with an error that names the text otherwise."""
    for name, left, top, mask in art.ink_masks():
        m = np.asarray(mask) > 100
        found = {}
        for k in (('left',) if plane.name == 'side' else ('top', 'front', 'rear')):
            u, v = plane.uv(MAPS[k])
            cx, cy = np.floor(u * K).astype(int) - left, np.floor((plane.h - v) * K).astype(int) - top
            ok = (cx >= 0) & (cx < m.shape[1]) & (cy >= 0) & (cy < m.shape[0]) & COVERED[k]
            g = GATES[plane.name]
            if g is not None: ok &= g(MAPS[k])
            idx = np.nonzero(ok)
            hit = int(m[cy[idx], cx[idx]].sum())
            if hit: found[k] = hit
        if plane.name == 'side' and found.get('left', 0) < 0.97 * int(m.sum()):
            sys.exit(f'ERROR: the text "{name}" ({what}) leaves the side view (it crosses the shoulder or the arch edge). Move it.')
        if len(found) > 1 and sorted(found.values())[-2] > 12:
            sys.exit(f'ERROR: the text "{name}" ({what}) crosses a seam between views of the atlas: {found} pixels per view. Move it.')

# --- race number plate: a white rounded square, a 2 mm rim that stays transparent (the paint color of the game shows), and a
# thin black line around it -------------------------------------------------------------------------------------------------
TILE = 224
PLATE_HALF, RIM, LINE = 0.0180, 0.0020, 0.0004      # half size of the white face, width of the rim, width of the black line [m]
def plate(n, mirror=False, angle=0.0):
    """(ink, hole) pictures of a plate with the number n, TILE x TILE px: the white face, the digits, and the black line are
    ink; the rim and everything outside are transparent; hole marks the rim (transparent in the atlas, too)."""
    T = TILE / K
    c = (T / 2, T / 2)
    a = Art(T, T, mirror)
    a.rrect(c, 2 * (PLATE_HALF + RIM + LINE), 2 * (PLATE_HALF + RIM + LINE), 0.0085, BLACK)
    a.rrect(c, 2 * (PLATE_HALF + RIM), 2 * (PLATE_HALF + RIM), 0.0080, (0, 0, 0, 0))
    a.rrect(c, 2 * PLATE_HALF, 2 * PLATE_HALF, 0.0060, WHITE)
    s = str(n)
    a.label(c, s, 0.0225 if len(s) == 1 else 0.0170, (22, 22, 26), b'Black', tracking=0.0 if len(s) == 1 else 0.02, angle=angle)
    h = Art(T, T, mirror)
    h.rrect(c, 2 * (PLATE_HALF + RIM), 2 * (PLATE_HALF + RIM), 0.0080, (255, 255, 255))
    h.rrect(c, 2 * PLATE_HALF, 2 * PLATE_HALF, 0.0060, (0, 0, 0, 0))
    return a.done(), h.done().getchannel('A')
SIDE_PLATE = (1346, 312)        # center of the plate in the side regions [px]: y = -0.186, z = +0.008
TOP_PLATE = (1024, 512)         # center on the roof [px]: y = -0.120, on the axis
def tile_corner(c): return (c[0] - TILE // 2, c[1] - TILE // 2)

# --- sides: lettering on the doors and the number plate ---------------------------------------------------------------------
def side_art(mirror):
    a = SIDE.art(mirror)
    # name on the white door, a black bar under it with a small spaced lettering
    a.label(p_side(-0.103, 0.0250), 'ONROAD RC', 0.0110, BLACK, b'Black', width_m=0.080, italic=0.15)
    a.poly([p_side(-0.063, 0.0140), p_side(-0.143, 0.0140), p_side(-0.143, 0.0170), p_side(-0.063, 0.0170)], BLACK)
    a.label(p_side(-0.103, 0.0155), 'SIMULATOR', 0.0016, WHITE, b'Bold', width_m=0.058, tracking=0.45)
    # wide-spaced lettering lower down, over the red and the pink
    a.label(p_side(-0.115, -0.0005), 'TOURING 1/10', 0.0090, BLACK, b'Bold', width_m=0.090, tracking=0.30)
    return a

# --- top: the stripe with the name on the windshield, the rear window, number, deck stickers, hood -----------------------------
def top_art():
    a = TOP.art()
    # black stripe across the top of the windshield (paint, not glass) with the name readable from the front
    ys = [-0.073 - 0.018 * k / 8 for k in range(9)]
    a.poly([p_top(CAB_ROOF(y) + 0.0005, y) for y in ys] + [p_top(-CAB_ROOF(y) - 0.0005, y) for y in reversed(ys)], BLACK)
    a.label(p_top(0.0, -0.0815), 'ONROAD RC', 0.0050, WHITE, b'Bold', width_m=0.044, tracking=0.12, angle=-90)
    # black stripe at the top of the rear window with a small name readable from behind
    ys = [-0.157 - 0.015 * k / 8 for k in range(9)]
    a.poly([p_top(0.0515, y) for y in ys] + [p_top(-0.0515, y) for y in reversed(ys)], BLACK)
    a.label(p_top(0.0, -0.1645), 'ONROAD RC', 0.0040, WHITE, b'Bold', width_m=0.030, tracking=0.12, angle=90)
    # stickers on the rear deck: a small white one in the middle with dark lettering, two orange squares with "RC" at the sides
    a.rrect(p_top(0.0, -0.262), 0.012, 0.030, 0.0020, WHITE)
    a.label(p_top(0.0, -0.262), 'TC 1/10', 0.0045, (30, 30, 34), b'Bold', width_m=0.022, angle=90)
    for s in (1, -1):
        a.rrect(p_top(s * 0.065, -0.262), 0.011, 0.011, 0.0025, ORANGE)
        a.label(p_top(s * 0.065, -0.262), 'RC', 0.0040, BLACK, b'Black', width_m=0.0066, angle=90)
    # small black slanted vents at the rear corners of the hood
    for s in (1, -1):
        xi, yi, xo, yo, t = s * 0.039, 0.0145, s * 0.051, 0.0095, 0.0030
        ln = math.hypot(xo - xi, yo - yi); nx, ny = -(yo - yi) / ln * t, (xo - xi) / ln * t
        a.poly([p_top(xi + nx, yi + ny), p_top(xo + nx, yo + ny), p_top(xo - nx, yo - ny), p_top(xi - nx, yi - ny)], BLACK)
    # small red lettering on the hood, readable from the front
    a.label(p_top(0.0, 0.0330), 'TC 1/10', 0.0045, RED, b'Bold', width_m=0.026, tracking=0.10, angle=-90)
    return a

# --- front plane: grille with a fine mesh, side openings, headlights, name above the grille ---------------------------------------
def front_art():
    a = FRONT.art()
    grille = [(-0.0440, 0.0025), (0.0440, 0.0025), (0.0400, -0.0125), (-0.0400, -0.0125)]
    a.poly([p_front(x, z) for x, z in grille], BLACK)
    # mesh: two sets of diagonal lines inside the grille (drawn into a separate layer and cut to the grille)
    mesh = Image.new('RGBA', a.im.size, (0, 0, 0, 0)); md = ImageDraw.Draw(mesh)
    pitch = 0.0030
    for i in range(-30, 31):
        for sg in (1, -1):
            x0, z0 = i * pitch, -0.0125
            md.line([a.px(p_front(x0, z0)), a.px(p_front(x0 + sg * 0.0150, z0 + 0.0150))], fill=(52, 54, 60, 255), width=max(1, int(0.00045 * K * SS)))
    inner = Image.new('L', a.im.size, 0)
    ImageDraw.Draw(inner).polygon([a.px(p_front(x * 0.94, z * 0.86 - 0.0005)) for x, z in grille], fill=255)
    a.im.alpha_composite(Image.composite(mesh, Image.new('RGBA', a.im.size, (0, 0, 0, 0)), inner))
    for s in (1, -1):
        def P(pts, col): a.poly([p_front(s * x, z) for x, z in pts], col)
        P([(0.0560, -0.0125), (0.0820, -0.0125), (0.0820, -0.0030), (0.0560, -0.0010)], BLACK)       # openings at the sides of the nose
        # headlight: a narrow angular housing, black frame, dark glass, white running-light line along the upper edge
        P([(0.0500, 0.0030), (0.0880, 0.0150), (0.0880, 0.0235), (0.0500, 0.0100)], BLACK)
        P([(0.0525, 0.0045), (0.0860, 0.0160), (0.0860, 0.0205), (0.0525, 0.0085)], (34, 38, 46))
        P([(0.0530, 0.0072), (0.0860, 0.0185), (0.0860, 0.0200), (0.0530, 0.0086)], (240, 244, 250))
    # the name sits above the grille, entirely on the front face of the nose (it reaches up to z = 0.0145 there)
    a.paste(line_image([('ONROAD', BLACK), ('RC', RED)], 0.0070, 0.0035, b'Black', width_m=0.056), p_front(0.0, 0.0098), italic=0.10, name='ONROAD RC (nose)')
    return a

# --- rear plane: tail lights, vents at the bottom, name -------------------------------------------------------------------------
def rear_art():
    a = REAR.art()
    for s in (1, -1):
        def P(pts, col): a.poly([p_rear(s * x, z) for x, z in pts], col)
        P([(0.0660, 0.0135), (0.0890, 0.0225), (0.0890, 0.0290), (0.0660, 0.0190)], (110, 14, 20))     # dark red light along the top edge
        P([(0.0660, 0.0178), (0.0890, 0.0278), (0.0890, 0.0290), (0.0660, 0.0190)], (232, 90, 70))      # lighter line at its top edge
        P([(0.0875, 0.0040), (0.0875, -0.0045), (0.0340, -0.0090), (0.0340, -0.0075)], BLACK)          # slanted opening at the bottom
    a.paste(line_image([('ONROAD', WHITE), ('RC', RED)], 0.0055, 0.0030, b'Black', width_m=0.056), p_rear(0.0, 0.0050), italic=0.10, name='ONROAD RC (tail)')
    return a

SIDE_A, TOP_A, FRONT_A, REAR_A = side_art(False), top_art(), front_art(), rear_art()
SIDE_LEFT, SIDE_RIGHT = SIDE_A.done(), side_art(True).done()
TOP_ART, FRONT_ART, REAR_ART = TOP_A.done(), FRONT_A.done(), REAR_A.done()
for plane, art, what in ((SIDE, SIDE_A, 'side'), (TOP, TOP_A, 'top'), (FRONT, FRONT_A, 'front'), (REAR, REAR_A, 'rear')):
    check_single_view(plane, art, what)

# --- race number plates in the planes ----------------------------------------------------------------------------------------
def plane_with(art, plate_ink, hole_ink, center):
    """A copy of the plane picture with the plate laid over it, and the hole picture of the plane."""
    im = art.copy()
    o = tile_corner(center)
    im.alpha_composite(plate_ink, o)
    hole = Image.new('L', art.size, 0)
    hole.paste(hole_ink, o)
    return im, hole
side_ink_l, side_hole_l = plate(NUMBER, False)
side_ink_r, side_hole_r = plate(NUMBER, True)
top_ink, top_hole = plate(NUMBER, False, 90.0)
SIDE_LEFT, HOLE_LEFT = plane_with(SIDE_LEFT, side_ink_l, side_hole_l, SIDE_PLATE)
SIDE_RIGHT, HOLE_RIGHT = plane_with(SIDE_RIGHT, side_ink_r, side_hole_r, SIDE_PLATE)
TOP_ART, HOLE_TOP = plane_with(TOP_ART, top_ink, top_hole, TOP_PLATE)
for plane, ink, c, what in ((SIDE, side_ink_l, SIDE_PLATE, 'plate on the side'), (TOP, top_ink, TOP_PLATE, 'plate on the roof')):
    o = tile_corner(c)
    a = Art(TILE / K, TILE / K)
    a.inks.append((what, 0, 0, ink.getchannel('A').resize((ink.size[0] * SS, ink.size[1] * SS))))
    a.inks = [(n, o[0] * SS + x, o[1] * SS + y, m) for n, x, y, m in a.inks]
    check_single_view(plane, a, what)

stamp(SIDE, SIDE_LEFT, PLANE_VIEWS['side'], hole=HOLE_LEFT)
stamp(SIDE, SIDE_RIGHT, ['right'], hole=HOLE_RIGHT)
# the pressed-in door has a ledge under the beltline whose normals point up: its pixels are read from the top view; the lettering
# and the plate continue over it from the side plane (otherwise a thin white line cuts through them)
LEDGE = lambda P: (np.abs(P[..., 0]) > 0.070) & (P[..., 2] < 0.0345) & (P[..., 2] > -0.012)
stamp(SIDE, SIDE_LEFT, ['top'], hole=HOLE_LEFT, gate=lambda P: LEDGE(P) & (P[..., 0] < 0))
stamp(SIDE, SIDE_RIGHT, ['top'], hole=HOLE_RIGHT, gate=lambda P: LEDGE(P) & (P[..., 0] > 0))
stamp(TOP, TOP_ART, PLANE_VIEWS['top'], hole=HOLE_TOP, gate=GATES['top'])
stamp(FRONT, FRONT_ART, PLANE_VIEWS['front'], gate=GATES['front'])
stamp(REAR, REAR_ART, PLANE_VIEWS['rear'], gate=GATES['rear'])

# --- window mask (SPEC.md 6.4): red = glass, green = glass and the dark frame around it; drawn in the top plane ---------------------
WS_FRONT, WS_BACK = 0.000, -0.073              # windshield: y of its lower and upper edge (above it a black stripe of paint)
RW_FRONT, RW_BACK = -0.172, -0.236             # rear window
RW_HALF = (0.0465, 0.0335)                      # half width of the rear window at its front and at its rear edge
SW_FRONT, SW_TIP = -0.040, -0.218              # side window: from the foot of the A pillar to the tip behind the B pillar
BPILLAR_Y, BPILLAR_W = -0.139, 0.003            # B pillar: dark only (green channel)
def windshield_half(y): return min(CAB_BASE(y) - 0.009, CAB_ROOF(y) - 0.0015)
def rear_half(y): return min(RW_HALF[0] + (RW_HALF[1] - RW_HALF[0]) * (y - RW_FRONT) / (RW_BACK - RW_FRONT), CAB_BASE(y) - 0.0095)
def side_window_depth(y):
    """Width in plan of the side window (from the beltline toward the roof): a long teardrop."""
    s = (SW_FRONT - y) / (SW_FRONT - SW_TIP)
    if s <= 0 or s >= 1: return 0.0
    rise = smoothstep(0.0, 0.30, s) ** 0.8
    fall = 1 - max(0.0, (s - 0.60) / 0.40) ** 1.5
    return (CAB_BASE(y) - CAB_ROOF(y) - 0.0055) * rise * fall

def windows():
    a = TOP.art()
    W = (255, 255, 255)
    n = 40
    ys = [WS_FRONT + (WS_BACK - WS_FRONT) * k / n for k in range(n + 1)]
    a.poly([p_top(windshield_half(y), y) for y in ys] + [p_top(-windshield_half(y), y) for y in reversed(ys)], W)
    ys = [RW_FRONT + (RW_BACK - RW_FRONT) * k / n for k in range(n + 1)]
    rw = rear_half
    a.poly([p_top(rw(y), y) for y in ys] + [p_top(-rw(y), y) for y in reversed(ys)], W)
    ys = [SW_FRONT + (SW_TIP - SW_FRONT) * k / 96 for k in range(97)]
    for s in (1, -1):
        a.poly([p_top(s * (CAB_BASE(y) - side_window_depth(y)), y) for y in ys] + [p_top(s * 0.100, y) for y in reversed(ys)], W)
    im = a.im.getchannel('A').filter(F.GaussianBlur(0.0026 * K * SS)).point(lambda v: 255 if v > 127 else 0)   # rounded corners ~3 mm
    cut = Image.new('L', im.size, 0)                                                                            # B pillar: not glass
    ImageDraw.Draw(cut).polygon([a.px(p_top(x, y)) for x, y in ((0.040, BPILLAR_Y + BPILLAR_W / 2), (0.110, BPILLAR_Y + BPILLAR_W / 2),
                                                                (0.110, BPILLAR_Y - BPILLAR_W / 2), (0.040, BPILLAR_Y - BPILLAR_W / 2))], fill=255)
    cut2 = Image.new('L', im.size, 0)
    ImageDraw.Draw(cut2).polygon([a.px(p_top(x, y)) for x, y in ((-0.040, BPILLAR_Y + BPILLAR_W / 2), (-0.110, BPILLAR_Y + BPILLAR_W / 2),
                                                                 (-0.110, BPILLAR_Y - BPILLAR_W / 2), (-0.040, BPILLAR_Y - BPILLAR_W / 2))], fill=255)
    im = Image.fromarray(np.minimum(np.asarray(im), 255 - np.maximum(np.asarray(cut), np.asarray(cut2))))
    glass = im.resize((im.size[0] // SS, im.size[1] // SS), Image.BOX)
    r = int(round(0.0020 * K))                                                                                # dark frame ~2 mm around the glass
    frame = glass.filter(F.MaxFilter(2 * r + 1))
    out = Image.merge('RGB', (glass, frame, Image.new('L', glass.size, 0)))
    return out
WINDOWS_OUT = out_path(MANIFEST['windows'])
windows().save(WINDOWS_OUT, optimize=True)
print('windows', WINDOWS_OUT)

# --- the atlas ----------------------------------------------------------------------------------------------------------------
atlas = np.zeros((ATLAS_H, ATLAS_W, 4), dtype=np.uint8)
for k in RGB:      # pixels that no surface of the view reaches (never sampled directly, but coarse mip levels average them in) take the colors around them
    near = np.asarray(Image.fromarray((COVERED[k] * 255).astype(np.uint8)).filter(F.MaxFilter(17))) > 0
    RGB[k] = pyramid_fill(RGB[k], near); HOLE[k][~near] = 0.0
for k, (x0, y0, w, h) in VIEWS.items():
    atlas[y0:y0 + h, x0:x0 + w, :3] = np.clip(np.round(RGB[k]), 0, 255)
    atlas[y0:y0 + h, x0:x0 + w, 3] = np.clip(np.round((1 - HOLE[k]) * 255), 0, 255)
atlas = Image.fromarray(atlas)
def spread(im, passes=4):
    """The color under transparent pixels = the color of the neighboring ink (filtering would otherwise pull toward black)."""
    rgb = im.convert('RGB'); alpha = im.getchannel('A')
    sp = Image.composite(rgb, Image.new('RGB', im.size, (128, 128, 128)), alpha)
    for _ in range(passes):
        sp = Image.composite(rgb, sp.filter(F.BoxBlur(3)), alpha)
    out = sp.convert('RGBA'); out.putalpha(alpha)
    return out
out = spread(atlas)
OUT = out_path(LIVERY['file'])
out.save(OUT, optimize=True)
print('atlas', OUT, out.size)

# --- race numbers 1-10: the plates (SPEC.md 6.3): columns = numbers, rows = left side, right side (mirrored), roof ----------------
NUMBERS = LIVERY['numbers']
for name, calc, want in (('side', tile_corner(SIDE_PLATE), NUMBERS['side']), ('top', tile_corner(TOP_PLATE), NUMBERS['top'])):
    if list(calc) != list(want):
        sys.exit(f'ERROR: the position of the number tile "{name}" computed by the generator is {list(calc)}, car.json has {list(want)}. '
                 f'Change "numbers.{name}" in {os.path.join(PKG, "car.json")} to {list(calc)}.')
nums = Image.new('RGBA', (TILE * 10, TILE * 3), (0, 0, 0, 0))
for n in range(1, 11):
    for row, (mirror, angle) in enumerate(((False, 0.0), (True, 0.0), (False, 90.0))):
        ink, _ = plate(n, mirror, angle)
        nums.paste(ink, ((n - 1) * TILE, row * TILE))
nums = spread(nums)
NUMS_OUT = out_path(NUMBERS['atlas'])
nums.save(NUMS_OUT, optimize=True)
print('numbers', NUMS_OUT, nums.size)
