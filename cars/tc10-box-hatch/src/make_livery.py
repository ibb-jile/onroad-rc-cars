"""Generate Twin rails and the window and number atlases from the finished GLB."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

package = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else package
manifest = json.loads((package / 'car.json').read_text(encoding='utf-8'))
spec = json.loads((package.parents[1] / 'classes' / (manifest['class'] + '.json')).read_text())
livery = manifest['liveries'][0]
numbers = livery['numbers']
box = spec['livery_box']
scale = 2048 / (1000 * box['length'])
front = 1000 * box['front']
height = 1000 * box['height']
half = 500 * box['width']
font_path = Path(__file__).resolve().parents[3] / 'tools' / 'fonts' / 'Inter.woff2'

CLEAR = (0, 0, 0, 0)
BLACK = (26, 27, 30, 255)
LINE = (11, 13, 16, 255)
MESH = (56, 59, 63, 255)
STEEL = (76, 89, 101, 255)
LIGHT = (226, 236, 244, 255)
LENS = (17, 26, 37, 255)
CREAM = (255, 229, 169, 255)
TAIL = (200, 20, 24, 255)


def read_shell():
    """Read the packed arrays from make_body.py, keeping only the outer sheet."""
    data = (package / manifest['models']['body']).read_bytes()
    size = struct.unpack_from('<I', data, 12)[0]
    gltf = json.loads(data[20:20+size])

    def array(i):
        a = gltf['accessors'][i]
        view = gltf['bufferViews'][a['bufferView']]
        dt = '<f4' if a['componentType'] == 5126 else '<u4'
        return np.frombuffer(data, dt, count=view['byteLength']//4,
                             offset=28+size+view['byteOffset']).reshape(-1, 3)

    mesh = next(m for m in gltf['meshes'] if m['name'] == 'Shell')
    for p in mesh['primitives']:
        role = gltf['materials'][p['material']]['name']
        if role not in ('Paint', 'Glass'):
            continue
        a = p['attributes']
        v = array(a['POSITION']) * 1000
        v[:, 1] -= 1000 * spec['ground']
        n = array(a['NORMAL'])
        t = array(p['indices'])
        # Only the outside has cuts at projection seams.
        yield role, v, n, t[:p['extras']['outer_triangles']]


def view(nx, ny, nz):
    return np.where(ny > .55, 'top', np.where(nz < -.5, 'front', np.where(nz > .5, 'rear', 'side')))


def surface(name):
    """Inverse projection of SPEC 6.2. Rasterize triangles in batches by bounding
    box size. Keep the interpolated position and normal at each texel center.
    The window mask always uses plan coordinates, regardless of the normal.
    """
    plan = name in ('top', 'windows')
    w, h = (2048 if plan or name == 'side' else 1024), (1024 if plan else 512)
    pix = np.zeros((h, w, 6), np.float32)
    depth = np.full((h, w), -np.inf, np.float32)
    for role, p, n, t in read_shell():
        if name == 'windows' and role != 'Glass':
            continue
        x, y, z = p.T
        horizontal = front + z if w == 2048 else half + (x if name == 'rear' else -x)
        vertical = half - x if plan else height - y
        uv = np.stack((horizontal, vertical), axis=1) * scale - .5
        if name != 'windows':
            views = view(*n.T)[t]
            # The GLB check guarantees that each triangle belongs to one view.
            if (views != views[:, :1]).any():
                raise ValueError(f'{role} triangle crosses a projection seam')
            t = t[views[:, 0] == name]
        if name == 'side':
            t = t[x[t].mean(axis=1) < 0]
        lo = np.maximum(0, np.ceil(uv[t].min(axis=1)).astype(int))
        hi = np.minimum([w-1, h-1], np.floor(uv[t].max(axis=1)).astype(int))
        size = hi - lo + 1
        area = size.prod(axis=1)
        attrs = np.column_stack((p, n))
        for power in range(19):
            ids = np.where((area >= 2**power) & (area < 2**(power+1)) & (size.min(axis=1) > 0))[0]
            step = max(1, 150000 >> power)
            for start in range(0, len(ids), step):
                batch = ids[start:start+step]
                idx = np.repeat(batch, area[batch])
                local = np.arange(len(idx)) - np.repeat(np.cumsum(area[batch])-area[batch], area[batch])
                u = lo[idx, 0] + local % size[idx, 0]
                v = lo[idx, 1] + local // size[idx, 0]
                a, b, c = t[idx].T
                sx, sy = (uv[b] - uv[a]).T
                tx, ty = (uv[c] - uv[a]).T
                dx, dy = u - uv[a, 0], v - uv[a, 1]
                det = sx * ty - sy * tx
                det[abs(det) < 1e-8] = np.nan
                j, k = (dx * ty - dy * tx) / det, (dy * sx - dx * sy) / det
                i = 1 - j - k
                hit = (i >= -1e-5) & (j >= -1e-5) & (k >= -1e-5)
                samples = sum(attrs[f[hit]] * weight[hit, None] for f, weight in ((a,i), (b,j), (c,k)))
                u, v = u[hit], v[hit]
                samples[:, 3:] /= np.linalg.norm(samples[:, 3:], axis=1, keepdims=True)
                x0, y0, z0, nx, ny, nz = samples.T
                d = y0 if plan else -x0 if name == 'side' else z0 if name == 'rear' else -z0
                keep = d > depth[v, u]
                if name != 'windows':
                    if (view(nx, ny, nz) != name).any():
                        raise ValueError(f'Interpolated normal leaves the {name} view')
                pix[v[keep], u[keep]] = samples[keep]
                depth[v[keep], u[keep]] = d[keep]
    return pix, np.isfinite(depth)


def inpoly(px, py, poly):
    """Vectorised point-in-polygon test, poly = [(a,b),...]."""
    c = np.zeros(np.shape(px), bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if yi != yj:
            c ^= ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
        j = i
    return c

def seg_dist(px, py, a, b):
    """Distance to a segment, for shut lines and stripes."""
    a = np.array(a, float)
    d = np.array(b, float) - a
    t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(px - a[0] - t * d[0], py - a[1] - t * d[1])


def stroke(x, y, pts, r):
    d = np.zeros_like(x, bool)
    for a, b in zip(pts, pts[1:]):
        d |= seg_dist(x, y, a, b) < r
    return d


def graphics(p, windows=False):
    """All colors are evaluated in the same 3D space on both sides of a seam."""
    x, y, z, nx, ny, nz = p.T
    x = abs(x)
    out = np.zeros((len(p), 4), dtype=np.uint8)

    def fill(mask, color):
        out[mask] = color

    # The windshield banner and the 3 side panes use the actual cabin height
    # at each point of the mask, including the compound curves of the corners.
    top = 110 + 7*(x/68)**2 - z
    bottom = z - 49 - 12*(x/73)**2
    margin = 73 - .47*(y-70) - x - 4*np.clip((z-107)/11, 0, 1) - 3*np.clip((68-z)/10, 0, 1)
    wind = (y > 70) & (bottom > 0) & (top > 0) & (margin > 0)
    if windows:
        # The mesh bounds the side panes and the rear window. The mask only
        # needs to cover their full width, including the inner sheet.
        side = (z > 65) & (z < 265) & (x > 53) & (abs(nx) > .55)
        rear = z > 250
        dots = (x%2.1-1.05)**2 + (top%2.1-1.05)**2
        glass = (wind & (margin > 1.8) & (top > 10) & (bottom > np.maximum(4, 7.6-.0008*x*x))
                 & (dots > .3*(14-top)))
        glass |= side | rear
        out[glass, 0] = 255
        out[side | rear | (wind & ((top > 9.5) | (margin < 1.5))), 1] = 255
        return out

    cabin = (y > 70) & (z > 51) & (z < 286)
    fill(cabin & (x < 43), BLACK)
    fill(cabin & (abs(x-47) < 1.3), CREAM)
    fill(cabin & (x < 20) & (z < 270), CLEAR)
    fill(cabin & (x < 20) & (z > 224+x*1.6), BLACK)
    fill(cabin & (x < 20) & (abs(z-219-x*1.6) < 1.9), CREAM)

    hood = (z < 58) & (y > 44) & (ny > .34)
    rail = 43 + .04*(z-45)
    fill(hood & (x < rail), BLACK)
    fill(hood & (abs(x-rail-4) < 1.6), CREAM)
    fill(hood & (x < 20) & (z > -57+2.25*x), CLEAR)
    fill(hood & (x < 20) & (abs(z+53-2.25*x) < 1.8), CREAM)
    fill(hood & (abs(x-54-.038*z) < .39), LINE)
    slot = hood & inpoly(x,z,[(23,-22), (38,-22), (39,7), (23,7)])
    fill(slot, LINE)
    fill(slot & ((z-.3*x)%5 < 1.45), STEEL)
    fill(slot & ((z-.3*x)%5 < .48), MESH)
    fill(wind & (top < 10), BLACK)
    fill(wind & (top > 8.6) & (top < 9.5), CREAM)

    side = (x > 76) & (z > 34) & (z < 222) & (y < 75+.032*(z-100))
    fill(side & (y < 27+.02*z), BLACK)
    fill(side & (abs(y-31-.02*z) < 1.9), CREAM)
    cut = z+.48*y
    fill(side & (cut > 148) & (cut < 206) & (y > 27+.02*z), CLEAR)
    fill(side & (cut > 148) & (cut < 185), BLACK)
    fill(side & (cut > 189) & (cut < 196), CREAM)
    fill(side & (cut > 200) & (cut < 203), BLACK)
    for band, region in (
        (z+.49*(y-76)-.28*(94-x), (x > 54+.038*z) & (z > -27) & (z < 38) & (y > 44)),
        (z+.48*(y-82)+.34*(x-90)-248, (x > 71) & (y > 53) & (y < 83) & (z > 210) & (z < 285))):
        fill(region & (band > -11) & (band < 7), BLACK)
        fill(region & (band > 10) & (band < 14), CREAM)
        fill(region & (band > 16) & (band < 18), BLACK)
    fill(side & (y < 15), BLACK)
    fill(side & inpoly(z,y,[(47,9.5),(52,12.2),(187,12.2),(175,9.5)]), CLEAR)
    fill(side & (abs(y-17.5) < .63), CREAM)
    gill = side & inpoly(z,y,[(39,25),(47,25),(51,57),(40,57)])
    fill(gill, LINE)
    fill(gill & (y%6 < 1.1), STEEL)
    for d in (138, 207):
        handle = 60+.05*(d-95)
        dist = seg_dist(z,y,(d-6,handle),(d+3,handle))
        fill(side & (dist < 1.7), LINE)
        fill(side & (dist < .74) & (y > handle-.1), STEEL)
    for seam in ([(64,74),(58,56),(58,22),(61,19),(189,19),(196,22),(208,47),(219,80)],
                 [(153,78),(151,46),(152,19)]):
        fill(side & stroke(z,y,seam,.36), LINE)

    f = z < -39
    h = y + .34*(z+74)
    lamps = [(31,44),(31,56),(36,59),(75,61),(85,58),(85,47),(81,44)]
    lamp = f & inpoly(x,h,lamps)
    fill(lamp, LINE)
    fill(lamp & inpoly(x,h,[(59+(u-59)*.91,54+(v-54)*.82) for u,v in lamps]), LENS)
    for center in (42,56,70):
        a = abs(x-center)
        d = np.maximum(a-3.6,0)**2 + (h-50.5)**2
        fill(lamp & (d < 10), STEEL)
        fill(lamp & (d < 5), BLACK)
        fill(lamp & (a < 3.6) & (abs(h-50.6) < 1.25), LIGHT)
    fill(lamp & (h > 55) & (h < 57.3) & (x > 34) & (x < 81), LIGHT)
    fill(lamp & (x > 78) & (x < 81) & (h > 48) & (h < 56), CREAM)
    intake = f & inpoly(x,y,[(0,13),(49,13),(53,18),(53,34),(49,37),(0,37)])
    mesh = intake & inpoly(x,y,[(0,16),(47,16),(49,19),(49,33),(0,33)])
    fill(intake, BLACK)
    fill(mesh, LINE)
    fill(mesh & (((x+y*1.35)%4 < .83) | ((x-y*1.35)%4 < .83)), MESH)
    fill(intake & (abs(y-23) < 1.1), LINE)
    fill(mesh & (y > 16) & (y < 16.75) & (x < 47), STEEL)
    duct = f & (x > 61) & (x < 83) & (y > 13) & (y < 38)
    fill(duct, BLACK)
    fill(duct & (x > 65) & (x < 79) & (y > 16) & (y < 35), MESH)
    fill(duct & (x > 66) & (x < 79) & (y > 18) & (y < 33) & ((y-.06*x)%4 < 1.4), LINE)
    fill(duct & (abs(y-25) < 1.4), CLEAR)
    fill(f & inpoly(x,y,[(0,9),(86,9),(89,14),(52,12),(0,12)]), CREAM)
    fill(f & (x < 31) & (h > 44) & (h < 53), BLACK)
    fill(f & (x < 28) & (h > 46) & (h < 51), MESH)
    cheek = f & (x > 80) & (y < 31)
    fill(cheek & inpoly(z,y,[(-74,8),(-67,15),(-41,29),(-50,16),(-41,8)]), BLACK)
    fill(cheek & inpoly(z,y,[(-72,10),(-61,15),(-41,26),(-47,19)]), CREAM)

    rear = z > 295
    fill(rear & inpoly(x,y,[(38,44),(44,41),(80,41),(85,59),(38,59)]), LENS)
    tail = rear & (x > 41) & (x < 79) & (y > 51) & (y < 57)
    fill(tail, TAIL)
    fill(tail & (y < 54) & (x%5 < 1.25), LINE)
    fill(rear & (x > 46) & (x < 77) & (y > 45) & (y < 48), LIGHT)
    fill(rear & inpoly(x,y,[(0,5),(80,5),(76,21),(56,21),(51,27),(0,27)]), BLACK)
    fill(rear & stroke(x,y,[(0,35),(54,35),(64,42),(67,69)],.42), LINE)
    fill(rear & (y < 22) & (x < 60) & (y > 17) & (x%4 < 1.8), MESH)
    fill(rear & inpoly(x,y,[(0,29),(61,29),(66,33),(61,32),(0,32)]), CREAM)
    fill(rear & (y < 44) & (y > 42) & (x < 16), LINE)
    fill(rear & (y > 42) & (y < 42.7) & (x < 14), STEEL)
    fill(rear & (x > 79) & (x < 86) & (y > 18) & (y < 34), BLACK)
    fill(rear & (x > 80) & (x < 85) & (y > 21) & (y < 32) & (y%3 < 1.2), MESH)
    return out


def extend_view(colors, covered, radius=20):
    """Copy the nearest surface RGBA into unused texels of this view only.

    Include clear surface samples as sources, so a stripe cannot grow across
    a paint gap. Search each nearby row at its closest covered column.
    """
    rim = Image.fromarray(covered.astype(np.uint8)).filter(ImageFilter.MaxFilter(2*radius+1))
    y, x = np.where(np.asarray(rim).astype(bool) & ~covered)
    h, w = covered.shape
    col = np.arange(w, dtype=np.int16)
    left = np.maximum.accumulate(np.where(covered, col, -w), axis=1)
    right = np.minimum.accumulate(np.where(covered, col, 2*w)[:, ::-1], axis=1)[:, ::-1]
    near = np.where(col - left <= right - col, left, right)
    best = np.full(len(y), radius**2+1)
    for dy in range(-radius, radius+1):
        row = np.clip(y+dy, 0, h-1)
        src = near[row, x]
        dist = (src-x)**2 + dy**2
        take = dist < best
        colors[y[take], x[take]] = colors[row[take], src[take]]
        best[take] = dist[take]


def draw_view(name):
    surface_points, covered = surface(name)
    colors = np.zeros((*covered.shape, 4), dtype=np.uint8)
    colors[covered] = graphics(surface_points[covered], name == 'windows')
    # Integrate the graphics near an edge, using the surface tangent plane
    # to recover subpixel positions in millimeters, including on steep glass.
    edge = np.zeros_like(covered)
    for axis in (0, 1):
        changed = (colors != np.roll(colors, 1, axis)).any(axis=2)
        edge |= changed | np.roll(changed, -1, axis)
    src = surface_points[edge & covered]
    nx, ny, nz = src[:, 3:].T
    total = np.zeros((len(src), 4), np.float32)
    for i in (-.375, -.125, .125, .375):
        for j in (-.375, -.125, .125, .375):
            if name in ('top', 'windows'):
                dx, dz = i, j
                dy = -(dx*nx + dz*nz) / np.maximum(.15, ny)
            elif name == 'side':
                dz, dy = i, j
                dx = -(dy*ny + dz*nz) / np.minimum(-.15, nx)
            else:
                dx, dy = i, j
                dz = -(dx*nx + dy*ny) / nz
            sample = src.copy()
            sample[:, 0] += dx/scale
            sample[:, 1] += dy/scale
            sample[:, 2] += dz/scale
            ink = graphics(sample, name == 'windows').astype(np.float32)
            if name != 'windows':
                ink[:, :3] *= ink[:, 3:] / 255
            total += ink
    total /= 16
    if name != 'windows':
        total[:, :3] *= 255 / np.maximum(total[:, 3:], 1)
    colors[edge & covered] = np.round(total).astype(np.uint8)
    if name == 'windows':
        extend_view(colors, covered, radius=8)
        return Image.fromarray(colors[:, :, :3]), covered
    extend_view(colors, covered)
    return Image.fromarray(colors), covered


def lettering(text, size, color):
    font = ImageFont.truetype(str(font_path), size)
    font.set_variation_by_name(b'Black')
    l, t, r, b = font.getbbox(text)
    im = Image.new('RGBA', (r-l, b-t))
    ImageDraw.Draw(im).text((-l,-t), text, font=font, fill=color)
    return im


def tile(n, row):
    plate = Image.new('RGBA', (896, 896))
    draw = ImageDraw.Draw(plate)
    for pad, color in [(98, LINE), (121, CREAM), (135, LINE), (150, (249,248,243,255))]:
        draw.rounded_rectangle((pad,pad,895-pad,895-pad), radius=124-pad//2, fill=color)
    digit = lettering(str(n), 593 if n < 10 else 446, LINE)
    plate.alpha_composite(digit, ((896-digit.width)//2, (896-digit.height)//2))
    if row == 1:
        plate = plate.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if row == 2:
        plate = plate.transpose(Image.Transpose.ROTATE_90)
    return plate.resize((224,224), Image.Resampling.LANCZOS)


def save(im, name):
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if im.mode == 'RGBA':
        alpha = im.getchannel('A')
        # Bleed edge RGB into transparent paint. Keep straight alpha in the file.
        rgb = im.convert('RGB')
        bleed = Image.new('RGB', im.size, (85,85,85))
        for _ in range(4):
            bleed = Image.composite(rgb, bleed.filter(ImageFilter.BoxBlur(2)), alpha)
        bleed.putalpha(alpha)
        im = bleed
    im.save(path, compress_level=9)
    print(name, im.size)


atlas = Image.new('RGBA', tuple(spec['livery_atlas']))
tiles = Image.new('RGBA', (2240,672))
for name, dest in [('side',(0,0)), ('top',(0,1024)), ('front',(0,2048)), ('rear',(1024,2048))]:
    picture, coverage = draw_view(name)
    if name in ('top', 'side'):
        u, v = numbers[name]
        assert coverage[v+20:v+204, u+20:u+204].all(), 'Race plate crosses a seam'
        if name == 'top':
            # Sun strip, readable from the nose.
            text = lettering('ONROAD RC', 125, LIGHT).resize((174, 18), Image.Resampling.LANCZOS)
            pos = (round((front+105)*scale)-9, 512-87)
            assert coverage[pos[1]:pos[1]+174, pos[0]:pos[0]+18].all()
            picture.alpha_composite(text.transpose(Image.Transpose.ROTATE_270), pos)
        for row in ([2] if name == 'top' else [0,1]):
            base = picture.copy()
            for n in range(1,11):
                panel = tile(n, row)
                tiles.paste(panel, ((n-1)*224, row*224))
                if n == 5:
                    base.alpha_composite(panel, (u,v))
            atlas.paste(base, (0, row*512))
    else:
        atlas.paste(picture, dest)
save(draw_view('windows')[0], manifest['windows'])
save(atlas, livery['file'])
save(tiles, numbers['atlas'])
