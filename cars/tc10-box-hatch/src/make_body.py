"""Generate the Box hatchback. Run in Blender in background mode with -- <package> [output].
Modeling coordinates are millimeters, X right, Y above ground, Z rearward.
"""
import bisect
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
check = '--check' in args
if check:
    args.remove('--check')
preview = '--preview' in args
if preview:
    args.remove('--preview')
package = Path(args[0]).resolve()
out = Path(args[1]).resolve() if len(args) > 1 else package
out.mkdir(exist_ok=True, parents=True)
manifest = json.loads((package / 'car.json').read_text(encoding='utf-8'))
spec = json.loads((package.parents[1] / 'classes' / (manifest['class'] + '.json')).read_text())
AXLE = -1000 * spec['ground']
BASE = 1000 * spec['wheelbase']
R = 1000 * spec['wheel_radius']
GAP = R + 4
FLOOR = 7.4

materials = {
    # Linear base color, roughness, metallic.
    'Paint': ((.78, .032, .012), .22, 0),
    'Glass': ((.013, .018, .026), .12, 0),
    'Black': ((.004, .004, .005), .75, 0),
    'Trim': ((1, .784, .397), .35, 0),
    'Steel': ((.16, .19, .23), .3, .7),
    'Carbon': ((.007, .008, .01), .67, 0),
    'Tire': ((.006, .006, .007), .88, 0),
    'Rim': ((.85, .85, .83), .38, 0),
    'Nut': ((.82, .11, .004), .35, 1),
}


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def normals(points, faces):
    # Angle-weighted normals keep a small quad from tilting a large neighbor.
    result = np.zeros_like(points)
    for i, ids in enumerate(faces.T):
        a = unit(points[faces[:, (i+1) % faces.shape[1]]] - points[ids])
        b = unit(points[faces[:, i-1]] - points[ids])
        weight = np.arccos(np.clip((a*b).sum(axis=1), -1, 1))
        np.add.at(result, ids, unit(np.cross(a, b)) * weight[:, None])
    return unit(result)


def smooth(a, b, x):
    t = min(1., max(0., (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + t * (b - a)


def curve(pts):
    """Monotone cubic interpolation through the section control points."""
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
        h = ys[i + 1] - ys[i]
        t = (y - ys[i]) / h
        return ((2 * t ** 3 - 3 * t ** 2 + 1) * vs[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i]
                + (-2 * t ** 3 + 3 * t ** 2) * vs[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1])
    return f


# Longitudinal sections of the squared fenders, hood, roof and window base.
width = curve([(-74, 89), (-62, 97), (-44, 98.8), (36, 98.8), (42, 97.6),
               (69, 90), (180, 90), (214, 98.8), (285, 98.8), (307, 96), (316, 88)])
hood = curve([(-74, 55), (-71, 60), (-57, 64.5), (46, 73.4), (192, 74),
              (291, 76), (310, 73), (316, 68)])
fender = curve([(-74, 55), (-67, 64), (-46, 73.5), (-12, 77.4), (30, 77),
                (54, 74.3), (168, 75), (201, 78), (223, 82), (280, 82), (303, 78), (316, 69)])
roof = curve([(24, 64), (48, 74), (84, 97.4), (108, 111), (128, 115.7),
              (214, 115), (257, 113.5), (265, 111), (270, 104), (288, 60)])
belt = curve([(24, 76), (100, 80), (207, 79), (259, 74), (288, 69)])


def sweep(s):
    return 12 * smooth(5, -74, s) - 10 * smooth(238, 316, s)


def side_station(z):
    s = z
    for _ in range(12):
        s = z - sweep(s)
    return s


def flank(y, z):
    """Door pressings run out before the arch lip and roll out at the sill."""
    w = width(side_station(z))
    d = math.hypot(min(abs(z), abs(z - BASE)), max(y - AXLE, 0)) - GAP
    door = smooth(40, 72, z) * smooth(217, 177, z)
    sill = 18 + .0016 * max(0, min(217, z) - 166)**2 * smooth(260, 225, z)
    foot = smooth(sill + 3, sill - 7, y)
    crease = 53 + .032 * z
    x = w + .42 * smooth(68, 18, y) + .68 * smooth(4, .6, d)
    x -= door * (1.5 * smooth(crease + 2, crease - 4, y) - 3.2 * foot + .7 * smooth(68, 62, y))
    x -= door * 1.4 * smooth(sill - 1, sill + 5, y) * smooth(sill + 16, sill + 3, y)
    x -= 1.3 * smooth(-40, -55, z) * smooth(46, 34, y) * smooth(11, 19, y)
    x -= 1.6 * smooth(297, 302, z) * smooth(40, 34, y) * smooth(8, 15, y)
    x += .65 * (smooth(-40, -58, z) + smooth(297, 311, z)) * foot
    return mix(x, w, smooth(46, 52, y) * (smooth(-53, -61, z) + smooth(300, 306, z)))


def crown(s, x):
    line = 54 + .038 * s - 7 * smooth(45, 180, s) - 5 * smooth(260, 282, s)
    t = min(1., max(0., (x - line) / 8))
    ramp = (t + .14 * smooth(0, 1, t)) / 1.14
    y = mix(hood(s) - .7 * (x / 55)**2, fender(s) - .0038 * (x - 81)**2, ramp)
    return y + 1.4 * smooth(29, 40, x) * smooth(51, 47, x) * smooth(-69, -41, s) * smooth(44, 21, s)


def top_row(z):
    """A continuous loft from the center to the side tangent, including the cabin.

    The section is located by its outside edge. Invert both plan sweeps there
    so the cabin and fender share one beltline. As the roof drops into the deck,
    flatten the unused part of its radius and redistribute the columns.
    """
    s = side_station(z)
    w = width(s)
    u = z
    for _ in range(10):
        bow = 14 * smooth(145, 20, u) - 6 * smooth(188, 302, u)
        foot = belt(u) - .34 * (fender(s) - 72)
        u = z - bow * (foot / 76)**2
    foot = max(foot, 70.)
    h = roof(u)
    rise = max(0, h - 2.7 - crown(s, foot))
    radius = min(6, rise * .75)
    edge = foot - .34 * (rise - radius)
    rail = edge - radius
    active = smooth(34, 67, u) * smooth(286, 272, u)
    bend = smooth(-25, 43, z) * smooth(305, 278, z)
    row = []

    def add(x, y, weight=1):
        t = x / w
        zs = s + sweep(s) * (.11 * t**2 + .89 * t**8)
        offset = u + bow * (x / 76)**2 - zs
        row.append((x, y, zs + bend * weight * offset))

    # Concentrate samples on the two folds of the hood and the roof rail.
    line = 54 + .038 * s - 7 * smooth(45, 180, s) - 5 * smooth(260, 282, s)
    samples = [0, 10, 20, 28, 32, 37, 41, 46, 48, line - 2, line, line + 1]
    for i, a in enumerate(samples):
        t = i / len(samples)
        x = mix(a, rail * t, active)
        add(x, max(crown(s, x), h - 2.7 * t*t) if 30 < u < 285 else crown(s, x))
    arc = [line + d for d in (2, 4, 6, 7, 8, 9.5, 12)]
    for i, a in enumerate(arc):
        angle = math.radians(i * 12)
        x = mix(a, rail + radius * math.sin(angle), active)
        y = h - 2.7 - radius * (1 - math.cos(angle))
        add(x, mix(crown(s, x), y, active))
    bottom = crown(s, foot)
    for i in range(1, 6):
        t = i / 5
        x = mix(mix(arc[-1], foot, t), mix(edge, foot, t), active)
        y = mix(h - 2.7 - radius, bottom, t)
        add(x, mix(crown(s, x), y, active))
    for t in (.09, .35, .68, 1):
        x = mix(foot, w - 2.7, t)
        add(x, crown(s, x), 1 - t)
    for i in range(1, 7):
        a = i * math.pi / 12
        x = w - 2.7 + 2.7 * math.sin(a)
        y = crown(s, w - 2.7) - 3 * (1 - math.cos(a))
        add(x, y, 0)
    row[-1] = (flank(y, z), y, z)
    return row


def side_point(y, z):
    return flank(y, z), y, z


def heights(z):
    # Split the side at axle height for the straight lower legs of the arch.
    sill = 18 + .0016 * max(0, min(217, z) - 166)**2 * smooth(260, 225, z)
    lower = [FLOOR, 11, sill - 4, sill - 2, sill, sill + 2, sill + 5, sill + 9, AXLE]
    crease = 53 + .032 * z
    top = top_row(z)[-1][1]
    c = min(crease, top - 8)
    upper = [mix(AXLE, c - 5, t) for t in (.4, .78, 1)]
    upper += [c - 3, c - 1, c + 1, c + 3, mix(c + 3, top, .5), top - 1.6, top]
    return lower, upper


def arch(axle):
    """Concentric loops at the cut, fanning out into regular fender stations."""
    columns = []
    count = 48
    for i in range(count + 1):
        angle = i * math.pi / count
        c, sn = -math.cos(angle), math.sin(angle)
        ring = [side_point(AXLE + r * sn, axle + r * c) for r in (GAP, GAP + .8, GAP + 2.3, GAP + 4)]
        za = axle + 40 * c
        zb = axle + 40 * mix(c, 2 * i / count - 1, .46)
        h = top_row(zb)[-1][1]
        _, edge = heights(axle + (40 if c > 0 else -40))
        for y in edge:
            t = (y - AXLE) / (edge[-1] - AXLE)
            ring.append(side_point(mix(AXLE + 40 * sn, h, t), mix(za, zb, t)))
        columns.append(ring)
    return columns


def bumper(z, side):
    """Wrap the front intake and the hatch around the swept end sections."""
    row = top_row(z)
    front = z < 0
    w = width(-74 if front else 316)
    columns = []
    for x, top, end in row:
        t = min(1, x / w)
        column = []
        for sy in side:
            v = (side[-1] - sy) / (side[-1] - FLOOR)
            y = mix(top, FLOOR, v)
            if front:
                recess = smooth(10, 16, y) * smooth(45, 39, y)
                lip = 5.7 * smooth(0, .27, v) + 3.3 * smooth(19, 9, y)
                lip -= recess * 4.5 * smooth(56, 49, x)
                lip += 1.4 * smooth(50, 57, x) * smooth(76, 66, x) * recess
                lip -= 2.8 * smooth(64, 71, x) * smooth(84, 78, x) * recess
            else:
                lip = 2 * smooth(0, .13, v) + 4 * smooth(44, 38, y) - 1.5 * smooth(32, 16, y)
                lip -= 1.8 * smooth(67, 50, x) * smooth(.08, .30, v) * smooth(37, 42, y)
            xx = x + (flank(y, z) - row[-1][0]) * smooth(.89, 1, t)
            column.append((x, top, end) if not v else (xx, y, end + (-1 if front else 1) * (1 - t**8) * lip))
        columns.append(column)
    return columns


def projection_edges(parts, points, n, groups):
    """Cut the outer skin at the view contours of the smooth normal field."""
    # Carry the material through the cuts so the fade is identical on
    # both sides of the boundary between the glass and the paint.
    triangles = np.vstack([np.column_stack((faces, np.full(len(faces), i)))
                           for i, faces in enumerate(groups.values())])
    data = np.column_stack((points, n, n[:, 1]-.55, abs(n[:, 2])-.5))
    # Avoid near-coincident cuts that produce slivers at float32 precision.
    fields = data[:, 6:8]
    fields[abs(fields) < .0005] = 0
    data, triangles = split_at(data, triangles, data[:, 6])
    # Stop the end/side contour at the top. Split the triangle across
    # the shared edge as well, so the three views meet without a T joint.
    end = np.where(data[:, 6] > 1e-10, 0, data[:, 7])
    data, triangles = split_at(data, triangles, end)
    # Below the side windows the normal turns rapidly over a short span.
    # A row on the top side of the fold keeps the gradient low in the
    # triangles that extend into the neighboring pixel of a shader quad.
    x, y, z = data[:, :3].T
    belt = (abs(x) > 76) & (abs(x) < 84) & (y > 70) & (y < 79) & (z > 70) & (z < 235)
    data, triangles = split_at(data, triangles, np.where(belt, data[:, 6]-.135, 0))
    triangles, material = triangles[:, :3], triangles[:, 3]
    top, end = data[triangles, 6:8].mean(axis=1).T
    view = np.where(top > 0, 0, np.where(end > 0, 1, 2))
    pairs, inverse = np.unique(np.column_stack((triangles.ravel(), np.repeat(view, 3))),
                               axis=0, return_inverse=True)
    ids, group = pairs.T
    p = data[ids, :3]
    normal = unit(data[ids, 3:6])
    faces = inverse.reshape(-1, 3)

    # Fade the angular offset away from each contour. Estimate distance
    # in millimeters from the closest cut point on either side of the fold.
    def fade(column, active):
        seam = p[active & (abs(data[ids, column]) < 1e-10)]
        weight = np.zeros(len(p))
        if not len(seam):
            return weight
        near = np.flatnonzero(active & (abs(data[ids, column]) < .4))
        for start in range(0, len(near), 256):
            sel = near[start:start+256]
            d = p[sel, None] - seam
            t = np.minimum(1, np.sqrt(np.einsum('ijk,ijk->ij', d, d).min(axis=1))/3)
            weight[sel] = (1-t)**2 * (1+2*t)
        return weight

    def adjust(axis, target, mask):
        v = normal[mask]
        old, new = v[:, axis], target[mask]
        v *= np.sqrt((1-new**2) / (1-old**2))[:, None]
        v[:, axis] = new
        normal[mask] = v

    def buffer(distance, gap, weight):
        # Flatten the gradient right at the cut for GPU helper lanes,
        # then blend back to the original slope over the next 3 mm.
        return np.maximum(gap, mix(distance, np.hypot(distance, gap), weight))

    top = group == 0
    side = group == 2
    ny = normal[:, 1]
    # Leave extra room for the steeper normals around the small fender
    # radius and at the intake, with a gradual transition at each end.
    shoulder = np.clip((abs(p[:, 0])-74)/8, 0, 1)
    intake = np.clip((-p[:, 2]-68)/7, 0, 1) * np.clip((55-p[:, 1])/6, 0, 1)
    gap = .043 + np.maximum(.025*shoulder, .018*intake)
    dy = buffer(abs(ny-.55), gap, fade(6, np.ones(len(p), bool)))
    dy = mix(dy, gap, .5 * shoulder * np.maximum(0, 1-abs(ny-.55)/.27))
    y = .55 + np.where(top, dy, -dy)
    adjust(1, y, (abs(ny-y) > 1e-10) & (ny < .93))
    nz = abs(normal[:, 2])
    dz = buffer(abs(nz-.5), .043, fade(7, ~top))
    z = .5 + np.where(side, -dz, dz)
    adjust(2, np.copysign(z, normal[:, 2]), ~top & (abs(nz-z) > 1e-10) & (nz < .93))
    # At a triple point, moving Z can push Y back across its limit.
    high = ~top & (normal[:, 1] > .55-gap)
    normal[high, 1] = .55-gap[high]
    normal[high, 0] = np.copysign(np.sqrt(1-(normal[high, 1:]**2).sum(axis=1)), normal[high, 0])
    for i, role in enumerate(groups):
        parts.add(role, p, faces[material == i], normal)


def edge_returns(parts, points, inner, n, border):
    """Continue the lower corner cuts through the black edge to the lining."""
    a, b = border.T
    p = np.stack([points[b], points[a], inner[a], inner[b]], axis=1).reshape(-1, 3)
    faces = np.arange(len(p)).reshape(-1, 4)
    field = np.zeros(len(p))
    field[faces[:, :2]] = abs(n[border[:, ::-1], 2])-.5
    field[abs(field) < .0005] = 0
    data, triangles = split_at(np.column_stack((p, normals(p, faces))), diagonal(p, faces), field)
    parts.add('Black', data[:, :3], triangles, unit(data[:, 3:6]))


def side_windows(points, inner, faces, n):
    """Cut the same outlines into both skins, sharing each cut across triangles."""
    outline = [(65,75), (69,80), (110,105), (120,108), (250,106), (257,103),
               (264,85), (261,82), (87,75)]
    x, y, z = points.T
    # Inward distance from each edge in side elevation. Stop at the turn
    # onto the windshield and the shoulder, as in the original mask.
    distance = 6 * (abs(n[:, 0]) - .37)
    for (a, b), (c, d) in zip(outline, outline[1:] + outline[:1]):
        edge = ((d-b)*(z-a) - (c-a)*(y-b)) / math.hypot(c-a, d-b)
        distance = np.minimum(distance, edge)
    # The lean and widths of the B and C pillars are measured in that plane.
    data = np.column_stack((points, inner, n, distance, z+.08*(y-74)-153, z-.14*(y-78)-219))
    triangles = diagonal(points, faces)
    frame = 1.25
    b_paint, b_frame = 2.1, 3.5
    c_paint, c_frame = 1.6, 2.9
    for column, levels in [(9, [0, frame]),
                           (10, [-b_frame, -b_paint, b_paint, b_frame]),
                           (11, [-c_frame, -c_paint, c_paint, c_frame])]:
        for level in levels:
            field = data[:, column] - level
            if column != 9:
                # A pillar ends on the frame. Split its neighbor at the
                # shared edge too, without extending cuts across the roof.
                field[data[:, 9] < -1e-8] = 0
            data, triangles = split_at(data, triangles, field)

    # Cut the rear window and its frame in the steep tail as well. The plan
    # mask has too few texels there. Trim each cut to the pane, side by side.
    def rear_edges():
        x, y, z = data[:, :3].T
        return np.column_stack((z-267+8*(x/57)**2, y-81-2*(x/63)**2, 62-.32*(y-78)-abs(x)))

    rear_frame = (.7, 1.25, 1.25)
    for inset in (0, 1):
        for i, width in enumerate(rear_frame):
            outer = rear_edges()
            edges = outer - np.multiply(inset, rear_frame)
            field = edges[:, i].copy()
            x, y, z = data[:, :3].T
            # Stay on the rear window to save triangles: the frame cuts end
            # at the outline, and the outline cuts just past its corners.
            # The tolerance keeps points on a cut, which can lie slightly
            # outside the curved edge between two mesh vertices.
            field[(z < 250) | (y < 76) | (abs(x) > 70) | (edges[:, :i] < -.1).any(axis=1)
                  | (outer < (-.1 if inset else -5)).any(axis=1)] = 0
            field[abs(field) < .02] = 0
            data, triangles = split_at(data, triangles, field)

    center = data[triangles].mean(axis=1)
    gap, b, c = center[:, 9:12].T
    band = gap >= 0
    pane = band & (abs(b) > b_paint) & (abs(c) > c_paint)
    glass = pane & (gap > frame) & (abs(b) > b_frame) & (abs(c) > c_frame)
    edges = rear_edges()[triangles].mean(axis=1)
    rear = ~band & (center[:, 2] > 250) & (edges > 0).all(axis=1)
    rear_glass = rear & (edges > rear_frame).all(axis=1)
    pane |= rear
    glass |= rear_glass
    # Retain the mask-controlled windshield.
    x, y, z = data[:, :3].T
    wind = (z < 120) & (abs(x) + .47*(y-70) < 73.3)
    mask = ~band & wind[triangles].any(axis=1)
    groups = {'Glass': triangles[glass | mask], 'Paint': triangles[~(pane | mask)],
              'Black': triangles[pane & ~glass]}
    return data[:, :3], data[:, 3:6], unit(data[:, 6:9]), groups


def split_at(data, triangles, field):
    """Interpolate vertex attributes at the zero contour. Copy face tags unchanged."""
    values = field[triangles[:, :3]]
    cut = (values.min(axis=1) < 0) & (values.max(axis=1) > 0)
    if not cut.any():
        return data, triangles
    extra, result, cache = [], [], {}
    for row in triangles[cut]:
        tri = row[:3]
        # Choose the same fan diagonal on the mirrored side of the car.
        mirror = data[tri[0], 0] < 0
        if mirror:
            tri = tri[[0,2,1]]
        sides = ([], [])
        for i, b in enumerate(tri):
            a = tri[i-1]
            if field[a]*field[b] < 0:
                u, v = sorted((a, b))
                if (u, v) not in cache:
                    t = field[u] / (field[u] - field[v])
                    cache[u, v] = len(data) + len(extra)
                    extra.append(mix(data[u], data[v], t))
                for side in sides:
                    side.append(cache[u, v])
            if field[b] <= 0:
                sides[0].append(b)
            if field[b] >= 0:
                sides[1].append(b)
        for side in sides:
            for j in range(2, len(side)):
                face = (side[0], side[j-1], side[j])
                if mirror:
                    face = (face[0], face[2], face[1])
                result.append((*face, *row[3:]))
    return np.vstack((data, extra)), np.vstack((triangles[~cut], result))


def diagonal(points, faces):
    # Mirror the diagonal too, including across the arched wheel lips.
    flipped = points[faces, 0].mean(axis=1) < 0
    faces = faces.copy()
    faces[flipped] = np.roll(faces[flipped], 1, axis=1)
    return faces[:, [0,1,2,0,2,3]].reshape(-1, 3)


def shell():
    verts, faces, glass = {}, [], []

    def vertex(point):
        key = tuple(round(v, 5) for v in point)
        return verts.setdefault(key, len(verts))

    def patch(grid, cabin=False, flip=False):
        for sign in (-1, 1):
            rows = [[vertex((sign*x, y, z)) for x, y, z in row] for row in grid]
            for j, (a, b) in enumerate(zip(rows, rows[1:])):
                for i in range(len(a) - 1):
                    face = (a[i], a[i+1], b[i+1], b[i])
                    faces.append(face[::-1] if (sign > 0) != flip else face)
                    glass.append(cabin and i < 24 and 35 < grid[j][i][2] < 290)

    stations = []
    for group in ([-62, -61, -59, -56, -53, -49, -45, -40],
                  [40, 42, 44, 46, 48, 50, 52, 54, 57, 60, 64, 69, 75, 82, 90, 98,
                   106, 112, 117, 122, 128, 138, 150, 162, 174, 184, 191, 194, 197, 200,
                   203, 206, 209, 212, 215, 217],
                  [297, 300, 302, 304, 305, 306]):
        columns = []
        for z in group:
            low, high = heights(z)
            columns.append([side_point(y, z) for y in low + high])
        patch(columns, flip=True)
        stations.extend(group)
        if group[-1] != 306:
            axle = group[-1] + 40
            rings = arch(axle)
            patch(rings, flip=True)
            stations.extend(col[-1][2] for col in rings[1:-1])
            for end in (rings[0], rings[-1]):
                low, _ = heights(end[3][2])
                patch([[side_point(y, p[2]) for y in low] for p in end[:4]], flip=end is rings[-1])
    patch([top_row(z) for z in stations], cabin=True)
    for z in (-62, 306):
        low, high = heights(z)
        patch(bumper(z, low + high), flip=z < 0)

    points = np.array(list(verts))
    faces = np.array(faces)
    glass = np.array(glass)
    edges = set()
    for face in faces:
        for i, b in enumerate(face):
            a = face[i-1]
            assert (a, b) not in edges, (points[a], points[b])
            edges.add((a, b))
    border = np.array([(a, b) for a, b in sorted(edges) if (b, a) not in edges])
    x, y, z = points.T
    assert np.all((y[border] < 8) | (abs(x[border]) > 95))
    # Relax the tangent changes at the hood edges and beltline.
    a, b = np.array(sorted(edges)).T
    relax = (z < -58) | (z > 302) | ((y > 70) & (z > 36) & (z < 292) & (abs(x) < 84))
    relax[border] = False
    for _ in range(3):
        avg = np.zeros_like(points)
        np.add.at(avg, a, points[b])
        avg /= np.bincount(a)[:, None]
        points[relax] = mix(points[relax], avg[relax], .32)
    points[:, 1] += (115.7 - y.max()) * np.clip((y - 108) / 7, 0, 1)
    x[abs(x) < 1e-10] = 0
    n = normals(points, faces)
    # Draw the inner skin in along the three mold axes. Keep the returns
    # radial at the wheels, where the crown is very close to the shoulder.
    well = np.minimum(abs(z), abs(z-BASE))
    # The hood ramp faces inward. Push down there, not across the fold.
    dx = np.clip(x / 65, -1, 1)
    dx *= 1 - np.clip((y-53)/10, 0, 1) * np.clip((80-abs(x))/14, 0, 1) * np.clip((56-z)/20, 0, 1)
    dy = np.clip((y - 43) / 15, 0, 1)
    dy *= 1 - np.clip((43 - well) / 6, 0, 1) * np.clip((abs(x)-93)/4, 0, 1)
    dz = np.clip((z-298) / 6, 0, 1) - np.clip((-z-43) / 14, 0, 1)
    dz += np.clip((z-260)/10, 0, 1) * np.clip((290-z)/8, 0, 1) * np.clip((75-abs(x))/12, 0, 1)
    inner = points - .8 * np.column_stack((dx, dy, dz))
    cut = np.unique(border)
    lip = cut[(abs(x[cut]) > 96) & (z[cut] >= -37) & (z[cut] <= BASE + 37)]
    inner[cut, 1] = y[cut]
    inner[lip, 2] = z[lip]
    inner[lip, 0] = x[lip] - np.sign(x[lip]) * 1.35
    center = np.array(manifest['shell_center']) * 1000 + [0, AXLE, 0]
    for layer in (points, inner):
        assert np.all(((layer-center) * [1, 1, .3] * n).sum(axis=1) > 0)
    assert np.all(((points-inner)*n).sum(axis=1) > .1)
    parts = Parts()
    body = diagonal(points, faces[~glass])
    outer, lining, shading, groups = side_windows(points, inner, faces[glass], n)
    groups['Paint'] = np.vstack((groups['Paint'], body))
    projection_edges(parts, outer, shading, groups)
    for role, triangles in groups.items():
        parts.add(role, lining, triangles[:, ::-1], -shading)
    edge_returns(parts, points, inner, n, border)
    return parts.object('Shell')


def triangulate(poly):
    """Clip ears in a counterclockwise polygon, including concave outlines."""
    ids = list(range(len(poly)))
    tris = []
    def side(a, b, p):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
    while len(ids) > 3:
        for j, b in enumerate(ids):
            a, c = ids[j-1], ids[(j+1) % len(ids)]
            if side(poly[a], poly[b], poly[c]) <= 1e-10:
                continue
            if any(min(side(poly[u], poly[v], poly[p]) for u, v in ((a,b), (b,c), (c,a))) >= -1e-10
                   for p in ids if p not in (a, b, c)):
                continue
            tris.append((a, b, c))
            ids.pop(j)
            break
        else:
            raise ValueError('Check outline')
    return np.array(tris + [ids])


class Parts:
    def __init__(self):
        self.groups = {}

    def add(self, role, points, faces, n=None):
        points, faces = np.asarray(points, float), np.asarray(faces)
        if n is None:
            n = normals(points, faces)
        if faces.shape[1] == 4:
            faces = diagonal(points, faces)
        idx, inverse = np.unique(faces.ravel(), return_inverse=True)
        self.groups.setdefault(role, []).append((points[idx], n[idx], inverse))

    def flat(self, role, quads):
        p = np.asarray(quads, float).reshape(-1, 3)
        self.add(role, p, np.arange(len(p)).reshape(-1, 4))

    def plate(self, points, a, b, role='Black', axis='x', bevel=.35):
        """Extrude a polygon with a mitered chamfer on both faces."""
        poly = np.array(points, float)
        if np.sum(poly[:, 0] * (np.roll(poly[:, 1], -1) - np.roll(poly[:, 1], 1))) < 0:
            poly = poly[::-1]
        a, b = sorted((a, b))
        if axis != 'z':
            a, b = b, a

        def ring(p, d):
            return np.column_stack((p, np.full(len(p), d)))[:, {'x': [2,1,0], 'y': [0,2,1], 'z': [0,1,2]}[axis]]

        offset = math.copysign(bevel, b-a)
        edge = unit(np.roll(poly, -1, axis=0) - poly)
        normal = edge[:, ::-1] * [-1, 1]
        bisector = unit(normal + np.roll(normal, 1, axis=0))
        inset = poly + bevel * bisector / np.maximum(.25, (bisector * normal).sum(axis=1, keepdims=True))
        lo, hi = ring(inset, a), ring(inset, b)
        faces = triangulate(inset)
        self.add(role, lo, faces[:, ::-1])
        self.add(role, hi, faces)
        rings = [lo, ring(poly, a+offset), ring(poly, b-offset), hi] if bevel else [lo, hi]
        for u, v in zip(rings, rings[1:]):
            self.flat(role, np.stack((u, np.roll(u, -1, axis=0), np.roll(v, -1, axis=0), v), axis=1))

    def object(self, name):
        return name, self.groups


def symmetric(half):
    return half + [(-x, z) for x, z in reversed(half) if x]


def aero():
    parts = Parts()
    half = [(0, -87), (49, -86), (73, -84), (87, -81), (95, -75), (99, -67),
            (99, -38), (73, -38), (56, -46), (0, -46)]
    parts.plate(symmetric(half), 5.1, 8.5, axis='y', bevel=.55)
    parts.plate([(295, 6), (323, 9), (323, 15), (303, 13)], -72, 72)
    for side in (-1, 1):
        for x in (19, 45, 67):
            parts.plate([(296, 5.6), (326, 5.6), (326, 16), (302, 19)], side*x, side*(x+1.6), bevel=.18)
        parts.plate([(side*x, y) for x, y in [(81, 6), (95.6, 6), (95.6, 8.5), (91, 9), (81, 9.2)]],
                    37, 220, axis='z')
        parts.plate([(166, 7), (219, 7), (219, 24), (216, 23), (198, 14)], 91*side, 96*side)
    return parts.object('GroundEffects')


def circle(z, y, radius, count):
    return [(z + radius * math.cos(i*math.tau/count), y + radius * math.sin(i*math.tau/count))
            for i in range(count)]


def wing():
    parts = Parts()
    angle = math.radians(10)
    blade = []
    for side in (1, -1):
        for k in (range(24) if side > 0 else range(23, -1, -1)):
            t = (1 - math.cos(math.pi * k / 24)) / 2
            thickness = 3.6 * 2.6 * (.75 * math.sqrt(t) - .35 * t - .4 * t*t)
            camber = -12 * t * (1 - t) + side * (.14 + thickness / 2)
            blade.append((278 + 44*t*math.cos(angle) - camber*math.sin(angle),
                          124 + 44*t*math.sin(angle) + camber*math.cos(angle)))
    parts.plate(blade, -88, 88, bevel=0)
    for side in (-1, 1):
        def pair(profile, x0, x1, role='Black', bevel=.3):
            parts.plate(profile, side*x0, side*x1, role, bevel=bevel)
        pair([(256, 105), (269, 93), (305, 124), (286, 123)], 39, 43)
        pair([(260, 103), (267, 109), (276, 89), (270, 87)], 36, 46)
        pair([(281, 120), (305, 122), (305, 125), (281, 124)], 36, 46)
        pair([(275, 129), (279, 116), (315, 116), (325, 122), (325, 135), (289, 135)], 87.6, 89.6)
        pair([(279, 128), (291, 133), (322, 133), (322, 130), (290, 130)], 89.55, 89.72, 'Trim', 0)
        for z, y in ((285, 122), (311, 126)):
            pair(circle(z, y, 1.15, 12), 89.5, 89.9, 'Steel', .1)
    return parts.object('Wing')


def chassis():
    parts = Parts()
    parts.plate([(-52, 11), (-41, 38), (5, 56), (265, 56), (302, 40), (302, 11)], -66, 66, 'Carbon')
    for axle in (0, BASE):
        for side in (-1, 1):
            # Backing plate and U-shaped liner. The latter blocks the view
            # through the opposite arch from low three-quarter angles.
            def arc(radius):
                angles = [i*math.pi/32 for i in range(33)]
                return ([(axle + radius, 10)] +
                        [(axle + radius*math.cos(t), AXLE + radius*math.sin(t)) for t in angles] +
                        [(axle - radius, 10)])
            parts.plate(arc(37.5), side*65, side*66.8, bevel=0)
            liner = arc(GAP + .7) + arc(GAP - .05)[::-1]
            parts.plate(liner, side*66.5, side*96.5, bevel=0)
    return parts.object('Chassis')


def wheel():
    parts = Parts()
    w = spec['wheel_width'] * 500

    def turn(profile, role, steps):
        """Revolve a section around X, preserving the lip and bead edges."""
        p = np.array([(x, y, z) for x, r in profile for z, y in circle(0, 0, r, steps)])
        ids = np.arange(len(p)).reshape(-1, steps)
        q = []
        for j, ring in enumerate(ids):
            other = ids[j-1]
            q.extend(zip(other, ring, np.roll(ring, -1), np.roll(other, -1)))
        q = np.array(q)
        a, b, c = p[q[:, 0]], p[q[:, 1]], p[q[:, 2]]
        if (np.cross(b-a, c-a) * a).sum() < 0:
            q = q[:, ::-1]
        if role == 'Rim':
            # Leave the face bright and the inside wall of the barrel dark.
            wall = np.arange(len(q)) // steps == 4
            parts.add('Carbon', p, q[wall])
            parts.add(role, p, q[~wall])
        else:
            parts.add(role, p, q)

    turn([(-w+.4, 23), (-w, 24.5), (-w, 28.7), (-w+.25, 30), (-w+1, 31.3), (-w+2.4, R),
          (w-2.4, R), (w-1, 31.3), (w-.25, 30), (w, 28.7), (w, 24.5), (w-.4, 23)], 'Tire', 64)
    turn([(-12.4, 23.8), (-12.4, 22.8), (-11.9, 22.2), (-9.6, 21.6), (11.8, 21.6),
          (11.8, 23.7)], 'Rim', 64)
    parts.plate(circle(0, 0, 8.8, 36), -9.3, 10.5, 'Rim', bevel=.7)
    for i in range(10):
        a = i * math.tau / 10
        spoke = [(r*math.sin(a)+t*math.cos(a), r*math.cos(a)-t*math.sin(a))
                 for r, t in [(7, -2.95), (22.2, -2.4), (22.2, 2.4), (7, 2.95)]]
        parts.plate(spoke, -8.8, -4.5, 'Rim', bevel=.5)
    parts.plate(circle(0, 0, 3.9, 6), -12.8, -9, 'Nut', bevel=.36)
    return parts.object('Wheel')


def export(objects, key):
    """Write the mesh arrays directly to glTF so smooth normals survive the trip."""
    data = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=list(range(len(objects))))],
                nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])
    blob = bytearray()

    def accessor(values, indices=False):
        values = values.astype('<u4' if indices else '<f4')
        view = dict(buffer=0, byteOffset=len(blob), byteLength=values.nbytes)
        acc = dict(bufferView=len(data['bufferViews']), count=len(values),
                   componentType=5125 if indices else 5126, type='SCALAR' if indices else 'VEC3')
        if not indices:
            acc.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        data['bufferViews'].append(view)
        data['accessors'].append(acc)
        blob.extend(values.tobytes())
        return len(data['accessors']) - 1

    count = 0
    roles = []
    for name, groups in objects:
        primitives = []
        for role, chunks in groups.items():
            if role not in roles:
                roles.append(role)
                color, rough, metal = materials[role]
                pbr = dict(baseColorFactor=[*color, 1], roughnessFactor=rough, metallicFactor=metal)
                data['materials'].append(dict(name=role, pbrMetallicRoughness=pbr))
            vertices, normals_, indices = zip(*chunks)
            p = np.concatenate(vertices)
            if key == 'body':
                p[:, 1] -= AXLE
            offsets = np.cumsum([0] + [len(v) for v in vertices])
            idx = np.concatenate([f + offset for f, offset in zip(indices, offsets)])
            count += len(idx) // 3
            attrs = dict(POSITION=accessor(p / 1000), NORMAL=accessor(np.concatenate(normals_)))
            primitive = dict(attributes=attrs, indices=accessor(idx, True), material=roles.index(role))
            if name == 'Shell' and role in ('Glass', 'Paint'):
                primitive['extras'] = dict(outer_triangles=len(indices[0]) // 3)
            primitives.append(primitive)
        data['nodes'].append(dict(name=name, mesh=len(data['meshes'])))
        data['meshes'].append(dict(name=name, primitives=primitives))
    data['buffers'] = [dict(byteLength=len(blob))]
    header = json.dumps(data, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 4)
    path = out / manifest['models'][key]
    path.write_bytes(struct.pack('<4sIII4s', b'glTF', 2, 28+len(header)+len(blob), len(header), b'JSON')
                     + header + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    print(path.name, count, 'triangles')


def oct16(n):
    """Round-trip unit vectors through two unsigned 16-bit octahedral coordinates."""
    def fold(xy):
        return np.where(xy >= 0, 1, -1) * (1-abs(xy[:, ::-1]))

    w = n / abs(n).sum(axis=1, keepdims=True)
    xy = np.where(w[:, 2:] < 0, fold(w[:, :2]), w[:, :2])
    xy = np.rint((xy+1)*32767.5)/32767.5-1
    z = 1-abs(xy).sum(axis=1, keepdims=True)
    return unit(np.column_stack((np.where(z < 0, fold(xy), xy), z)))


def projection_errors(n, x):
    """Check all corners, the barycentric grid and the regions between samples."""
    y, z = n[:, 0, 1], n[:, 0, 2]
    top = y > .55
    side = ~top & (abs(z) <= .5)
    # The shader chooses the left or right side from position alone.
    bad = side & ((x > 0) != (x[:, :1] > 0)).any(axis=1)
    clearance = np.full(len(n), np.inf)
    for i in range(13):
        for j in range(13-i):
            v = unit(i*n[:, 0] + j*n[:, 1] + (12-i-j)*n[:, 2])
            ny, nz = v[:, 1], v[:, 2]
            margin = np.where(top, ny-.55, .55-ny)
            end = np.where(side, .5-abs(nz), np.sign(z)*nz-.5)
            clearance = np.minimum(clearance, np.where(top, margin, np.minimum(margin, end)))
    bad |= clearance < .03

    # Renormalizing a convex combination can only increase a positive
    # lower bound. For each upper bound c, bound the squared component by
    # c² times the squared length. Check every cross term in the expansion
    # since all products of barycentric weights are nonnegative.
    dot = (n*np.roll(n, -1, axis=1)).sum(axis=2)
    for active, value, limit in [(~top, np.maximum(n[:, :, 1], 0), .52),
                                 (side, n[:, :, 2], .47)]:
        bad |= active & (value*np.roll(value, -1, axis=1) > limit**2*dot).any(axis=1)
    return bad, clearance.min()


def check_body(path):
    """Read the actual float32 attributes and indices from the packed GLB."""
    blob = path.read_bytes()
    size = struct.unpack_from('<I', blob, 12)[0]
    gltf = json.loads(blob[20:20+size])

    def array(i):
        a = gltf['accessors'][i]
        view = gltf['bufferViews'][a['bufferView']]
        dtype = '<f4' if a['componentType'] == 5126 else '<u4'
        return np.frombuffer(blob, dtype, count=view['byteLength']//4,
                             offset=28+size+view['byteOffset']).reshape(-1, 3)

    shell = next(m for m in gltf['meshes'] if m['name'] == 'Shell')
    errors = 0
    for primitive in shell['primitives']:
        role = gltf['materials'][primitive['material']]['name']
        if role not in ('Paint', 'Glass'):
            continue
        attrs = primitive['attributes']
        points = array(attrs['POSITION'])
        normals = array(attrs['NORMAL']).astype(float)
        triangles = array(primitive['indices'])
        # Older exports have an equal number of inner and outer triangles.
        count = primitive.get('extras', {}).get('outer_triangles', len(triangles)//2)
        x = points[triangles[:count], 0]
        bad = np.zeros(count, bool)
        radial = (points-manifest['shell_center'])*[1, 1, .3]
        minimum = np.inf
        for n in (unit(normals), oct16(normals)):
            outside = (n*radial).sum(axis=1) > 0
            if not outside[triangles[:count]].all() or outside[triangles[count:]].any():
                raise ValueError(f'{role} outer triangle range disagrees with the shader inside test')
            failed, gap = projection_errors(n[triangles[:count]], x)
            bad |= failed
            minimum = min(minimum, gap)
        print(f'{role} {count} outer triangles, {bad.sum()} projection errors, '
              f'minimum sampled margin {minimum:.6f}')
        errors += bad.sum()
    if errors:
        raise ValueError(f'{errors} triangles lack a 0.03 projection margin')


def studio_preview():
    """Optional Cycles render of the exported models and the default atlas."""
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(package / manifest['models']['body']))
    bpy.ops.import_scene.gltf(filepath=str(package / manifest['models']['wheel']))
    wheel_mesh = bpy.data.objects['Wheel']
    for z in (0, spec['wheelbase']):
        for sign in (-1, 1):
            obj = wheel_mesh.copy()
            scene.collection.objects.link(obj)
            obj.location = (sign * spec['half_track'], -z, 0)
            obj.rotation_euler.z = math.pi if sign > 0 else 0
    bpy.data.objects.remove(wheel_mesh, do_unlink=True)

    def shader(role):
        tree = bpy.data.materials[role].node_tree
        bsdf = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')

        def link(value, socket):
            if isinstance(value, (tuple, float, int)):
                socket.default_value = value
            else:
                tree.links.new(value, socket)

        def node(kind, *inputs, **options):
            item = tree.nodes.new('ShaderNode' + kind)
            for key, value in options.items():
                setattr(item, key, value)
            for i, value in enumerate(inputs):
                link(value, item.inputs[i])
            return item.outputs

        def op(kind, a, b):
            return node('Math', a, b, operation=kind)[0]

        def add(a, b):
            return op('ADD', a, b)

        def mul(a, b):
            return op('MULTIPLY', a, b)

        def choose(test, yes, no):
            return add(mul(test, yes), mul(op('SUBTRACT', 1, test), no))

        def sample(path, u, v, mask=False):
            image = bpy.data.images.load(str(package / path), check_existing=True)
            if mask:
                image.colorspace_settings.name = 'Non-Color'
            uv = node('CombineXYZ', u, op('SUBTRACT', 1, v), 0)[0]
            return node('TexImage', uv, image=image, extension='EXTEND')

        # World-space Blender axes (X, -Z, Y) with an identity body transform.
        geo = node('NewGeometry')
        x, forward, up = node('SeparateXYZ', geo['Position'])
        nx, nf, nu = node('SeparateXYZ', geo['Normal'])
        box = spec['livery_box']
        s = mul(op('SUBTRACT', box['front'], forward), 1 / box['length'])
        h = op('SUBTRACT', 1, mul(op('SUBTRACT', up, spec['ground']), 1 / box['height']))
        h = node('Clamp', h, .002, .998)[0]
        a = op('SUBTRACT', .5, mul(x, 1 / box['width']))
        top = op('GREATER_THAN', nu, .55)
        front = op('GREATER_THAN', nf, .5)
        rear = op('LESS_THAN', nf, -.5)
        side = op('GREATER_THAN', x, 0)
        u = choose(top, s, choose(front, mul(.5, a), choose(rear, op('SUBTRACT', 1, mul(.5, a)), s)))
        v = choose(top, add(.4, mul(.4, a)), add(mul(.2, h), choose(add(front, rear), .8, mul(.2, side))))
        decal = sample(manifest['liveries'][0]['file'], u, v)
        color = node('MixRGB', decal['Alpha'], (.81, .02, .006, 1), decal['Color'])[0]
        coat = 1.
        if role == 'Glass':
            mask = sample(manifest['windows'], s, a, True)
            glass, frame, _ = node('SeparateXYZ', mask['Color'])
            color = node('MixRGB', frame, color, (.004, .004, .004, 1))[0]
            color = node('MixRGB', glass, color, (.002, .0024, .003, 1))[0]
            link(op('SUBTRACT', 1, mul(.16, glass)), bsdf.inputs['Alpha'])
            coat = op('SUBTRACT', 1, glass)
        link(color, bsdf.inputs['Base Color'])
        link(coat, bsdf.inputs['Coat Weight'])
        link(.05, bsdf.inputs['Coat Roughness'])

    for role in ('Glass', 'Paint'):
        shader(role)
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, spec['ground']))
    floor = bpy.data.materials.new('StudioFloor')
    floor.diffuse_color = (.55, .57, .6, 1)
    bpy.context.object.data.materials.append(floor)
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.color = (.4, .4, .4)
    center = Vector((0, -.1195, .028))
    for pos, power, size in [((-.48, .23, .72), 10, .66), ((.48, -.51, .55), 8, .45)]:
        bpy.ops.object.light_add(type='AREA', location=pos)
        light = bpy.context.object
        light.rotation_euler = (center-light.location).to_track_quat('-Z', 'Y').to_euler()
        light.data.energy = power
        light.data.size = size
    bpy.ops.object.camera_add(location=center + Vector((-.72, .89, .414)).normalized() * 1.8)
    camera = bpy.context.object
    camera.rotation_euler = (center-camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.lens = 123
    scene.camera = camera
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 92
    scene.render.filepath = str(out / manifest['preview'])
    bpy.ops.render.render(write_still=True)


if check:
    check_body(out / manifest['models']['body'])
elif preview:
    studio_preview()
else:
    export([shell(), aero(), wing(), chassis()], 'body')
    check_body(out / manifest['models']['body'])
    export([wheel()], 'wheel')
