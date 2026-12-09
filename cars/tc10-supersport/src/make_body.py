"""Generates the body and the wheel (glTF) of the 1/10 touring car mid-engine supersport coupe package.

Run:  Blender -b -P make_body.py -- <package dir> [preview.png | -] [mesh parameter] [output dir]
  e.g. Blender -b -P make_body.py -- $PWD/.. - 15
The wheelbase, half track (preview), wheel radius and width, and ground height are read from the class file
<package dir>/../../classes/<class>.json (the class id comes from car.json). The files are written under the names
from the manifest (models.body, models.wheel: body.glb, wheel.glb) into the package dir, or into the output dir
when one is given.
Coordinates in Blender: X right, Y forward, Z up (the glTF export converts them to the axes of the standard,
see SPEC.md section 2).
Origin = center of the front axle at wheel-center height.
The materials Paint, Paint2, Glass, Black, Tire, Rim, and Nut are roles that the loader replaces with its own
materials (SPEC.md 5.2); the livery, the lights, and the grille mask are decals from the atlas (make_livery.py,
SPEC.md 6.1 and 6.2) that the loader projects from the side, top, front, and rear. The chassis materials (Carbon,
Alu, Anod, MountGreen, ...) stay as exported in the glTF. Node names follow SPEC.md 5.3; the window mask is described
in SPEC.md 6.4.
Preview: <preview>_side/_front/_rear/_top.png (side and top are orthographic, 1 px of the side view = 0.377 mm).

Objects of the body file:
  Shell        painted shell with the front lip (materials Paint and Glass), identity transform
  Wing         wing blade (Paint2), WingPlateL and WingPlateR: its small end plates (Paint2)
  WingMounts   the two wide posts that carry the wing (own material MountGreen)
  Chassis      hardware under the shell (hidden on ghost cars, SPEC.md 5.3)

The mesh parameter is an integer n (default 15) that sets the number of lengthwise stations of the loft
(52 + n mod 7) and nudges the half width by n x 10 um. A different value gives a slightly different tessellation
of the same shape. The default reproduces the published model.

Shape: a mid-engine supersport coupe. A long, low, wedge-shaped nose over a flat front lip in body color (the lowest
and foremost part of the car, 3 mm thick), bulged front fenders with a slightly lower hood between them, the cabin moved
far forward (a very raked windshield, a smooth arch of a roof, tall side windows that lean 23 degrees from the
vertical above a lowered beltline), a long fastback rear window, a short rear deck with a shallow trough between
higher flanks, big rear fenders, a high tail that is cut out at the bottom, and a small, nearly flat full-span wing with
small end plates on two wide posts. Two body posts stand out of the hood and two out of the rear deck. A flat black
wall behind every tire fills the gap between the tire and the arch cut.
"""
import bpy, bmesh, math, sys, bisect
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
import os, json
if not argv:
    sys.exit('ERROR: missing package dir (Blender -b -P make_body.py -- <package dir> [preview.png | -] [mesh parameter] [output dir])')
PKG = argv[0]
PREVIEW = argv[1] if len(argv) > 1 and argv[1] != '-' else None
OUT = argv[3] if len(argv) > 3 else PKG
os.makedirs(OUT, exist_ok=True)
MANIFEST = json.load(open(os.path.join(PKG, 'car.json'), encoding='utf-8'))
CLASS = json.load(open(os.path.join(PKG, '..', '..', 'classes', MANIFEST['class'] + '.json'), encoding='utf-8'))
BODY_FILE = MANIFEST['models']['body']
WHEEL_FILE = MANIFEST['models']['wheel']

WHEELBASE = CLASS['wheelbase']
HALF_TRACK = CLASS['half_track']
GROUND = CLASS['ground']          # z of the ground (the wheel center is at 0)
# argv[2]: mesh parameter n (integer, default 15): the number of lengthwise stations of the loft is 52 + n mod 7
# and the half width is nudged by n x 10 um; a different value gives a slightly different tessellation of the
# same shape
MESH_PARAM = int(argv[2]) if len(argv) > 2 else 15
HALF_W = 0.0970 + 1e-5 * MESH_PARAM   # half width across the fenders
NOSE, TAIL = 0.0715, -0.317          # NOSE = the front face of the painted nose; the lip sticks out 8.5 mm ahead of it
LIP_FRONT = 0.080

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

def mat(name, rgb, metal=0.0, rough=0.4, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*rgb, 1)
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    b.inputs['Alpha'].default_value = alpha
    m.diffuse_color = (*rgb, 1)     # color for the preview (Workbench)
    return m

M = {n: mat(n, *a) for n, a in {
    'Paint': ((0.85, 0.06, 0.05), 0.0, 0.25), 'Paint2': ((0.95, 0.95, 0.95), 0.0, 0.3),
    'Glass': ((0.02, 0.02, 0.03), 0.0, 0.05), 'Black': ((0.02, 0.02, 0.02), 0.0, 0.6),
    'Tire': ((0.03, 0.03, 0.03), 0.0, 0.85), 'Rim': ((0.9, 0.9, 0.88), 0.6, 0.3),
    'Nut': ((0.9, 0.35, 0.05), 1.0, 0.35),
    'MountGreen': ((0.11, 0.58, 0.05), 0.0, 0.3),      # wing posts: not a role, stays as authored
    # chassis under the body (visible through the wheel arches, the windows, and from behind)
    'Carbon': ((0.008, 0.008, 0.009), 0.0, 0.7), 'Alu': ((0.75, 0.76, 0.78), 1.0, 0.35),
    'Anod': ((0.9, 0.35, 0.05), 1.0, 0.35), 'Spring': ((0.12, 0.12, 0.14), 0.3, 0.45),
    'Battery': ((0.05, 0.05, 0.06), 0.0, 0.45), 'BatLabel': ((0.2, 0.2, 0.22), 0.0, 0.5),
    'MotorCan': ((0.09, 0.09, 0.1), 0.8, 0.4), 'Gear': ((0.8, 0.8, 0.75), 0.0, 0.6),
    'Foam': ((0.012, 0.012, 0.012), 0.0, 1.0)}.items()}

def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)

def curve(pts):
    """Smooth curve without overshoot (monotone cubic) through the points (y, value) -> function of y."""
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

# --- side and center along the length (y): heights above the ground [m] ---
# measured on side photos of a 190 mm body (0.76 mm/px, wheel centers at 162 and 500 px, the body on a stand
# sits 6 mm higher than on the carpet); the tail is cut out at the bottom (tires and chassis are visible)
H_BOTTOM = curve([(TAIL, 0.023), (-0.300, 0.023), (-0.288, 0.010), (0.045, 0.010), (0.066, 0.0105), (NOSE, 0.0105)])
H_CREASE = curve([(TAIL, 0.038), (-0.305, 0.046), (-0.285, 0.056), (-0.257, 0.058), (-0.215, 0.056), (-0.050, 0.041), (0.0, 0.035),
                  (0.045, 0.030), (NOSE, 0.0165)])                         # character line = widest place
# fender edge / beltline: bulged fenders over both axles, the beltline rises slowly toward the rear
H_SHOULDER = curve([(TAIL, 0.0480), (-0.314, 0.0510), (-0.308, 0.0575), (-0.300, 0.0630), (-0.285, 0.0750),
                    (-0.240, 0.0752), (-0.215, 0.0750), (-0.200, 0.0744), (-0.180, 0.0734), (-0.160, 0.0720),
                    (-0.140, 0.0708), (-0.120, 0.0703), (-0.100, 0.0707), (-0.080, 0.0713), (-0.060, 0.0720),
                    (-0.040, 0.0738), (-0.030, 0.0752), (-0.014, 0.0750), (0.0015, 0.0745), (0.0167, 0.0728),
                    (0.0319, 0.0680), (0.0395, 0.0624), (0.0471, 0.0567), (0.0523, 0.0520), (0.057, 0.0455),
                    (0.064, 0.0335), (NOSE, 0.0215)])
# (in the doors the beltline dips to the lower edge of the side windows measured on the side photos)
# center: a very raked windshield, a smooth arch of a roof, a fastback rear window, a short deck, a high tail
H_CENTER = curve([(TAIL, 0.0475), (-0.314, 0.0500), (-0.308, 0.0565), (-0.300, 0.0620), (-0.285, 0.0740),
                  (-0.255, 0.0745), (-0.236, 0.0764), (-0.220, 0.0788), (-0.200, 0.0858), (-0.180, 0.0943),
                  (-0.160, 0.1012), (-0.140, 0.1072), (-0.120, 0.1103), (-0.097, 0.1052), (-0.075, 0.0978),
                  (-0.052, 0.0892), (-0.029, 0.0793), (-0.010, 0.0740), (0.0167, 0.0720), (0.0319, 0.0705),
                  (0.0395, 0.0665), (0.0471, 0.0612), (0.0523, 0.0564), (0.057, 0.0507), (0.064, 0.0385),
                  (NOSE, 0.0225)])                                          # hood, windshield, roof, deck, tail
CAB_BASE_OLD = curve([(-0.25, 0.0495), (-0.215, 0.058), (-0.17, 0.0675), (-0.12, 0.0725), (-0.07, 0.0720),
                  (-0.03, 0.0625), (0.0, 0.0555), (0.014, 0.0505)])         # bottom of the windows (half width)
CAB_ROOF = curve([(-0.25, 0.0285), (-0.22, 0.0345), (-0.17, 0.0445), (-0.12, 0.0495), (-0.07, 0.0505),
                  (-0.03, 0.0500), (0.0, 0.0440), (0.014, 0.040)])          # roof edge (half width)

SIDE_GLASS = math.tan(math.radians(23.0))    # side windows lean 23 degrees from the vertical

def cab_base(y):         # half width at the bottom of the side windows: the glass is as steep as SIDE_GLASS says
    dz = max(0.014, H_CENTER(y) - 0.008 - (H_SHOULDER(y) + 0.002))
    new = CAB_ROOF(y) + 0.0045 + SIDE_GLASS * dz
    t = smoothstep(-0.020, -0.070, y)                  # the windshield keeps its old width
    return CAB_BASE_OLD(y) + t * (new - CAB_BASE_OLD(y))

def canopy(y):           # 0 hood/tail, 1 cabin
    return smoothstep(0.004, -0.040, y) * (1 - smoothstep(-0.215, -0.248, y))

def bump(y, c, half=0.07):
    u = (y - c) / half
    return max(0.0, 1 - u * u) ** 2

WAIST = 0.0085           # how much narrower the body is between the axles than across the fenders

def door(y):             # 1 on the doors between the arches (pressed-in side), 0 at the fenders
    return smoothstep(-0.035, -0.080, y) * (1 - smoothstep(-0.165, -0.210, y))

def plan_w(y):           # plan view at the character line: fenders over the wheels, a narrower waist, a blunt nose, a square tail
    w = HALF_W - WAIST + WAIST * max(bump(y, 0.0, 0.075), bump(y, -WHEELBASE, 0.075))   # fenders stand out of the narrower waist
    if y > 0.010:
        t = min(1.0, (y - 0.010) / (NOSE - 0.010)); w *= (1 - (0.985 * t) ** 3.2) ** (1 / 3.2)    # ends in a wide flat nose face
    if y < -0.292:
        t = min(1.0, (-0.292 - y) / (-0.292 - TAIL)); w *= (1 - (0.985 * t) ** 5) ** (1 / 5)      # ends in a flat tail face
    return w

def scoop(y):            # recess of the rocker panel below the character line between the arches
    return 0.004 * smoothstep(-0.030, -0.075, y) * (1 - smoothstep(-0.175, -0.212, y))

def profile(y):
    """Half of the cross-section profile (x>=0), 10 points from the bottom edge of the side to the roof center."""
    w = plan_w(y)
    s = min(1.0, w / (HALF_W - WAIST))       # toward the ends the offsets shrink to zero
    hb, hc, hs, hm = H_BOTTOM(y), H_CREASE(y), H_SHOULDER(y), H_CENTER(y)
    g = canopy(y)
    side = [
        (max(0.0, w - (scoop(y) + 0.005) * s), hb),         # 0 bottom edge (rocker panel)
        (max(0.0, w - (scoop(y) + 0.001) * s), hb + 0.4 * (hc - hb)),   # 1 rocker panel
        (w, hc),                                             # 2 character line
        (max(0.0, w - (0.0025 + 0.0055 * door(y)) * s), max(hc + 0.3 * (hs - hc), hs - 0.010)),   # 3 upper side: on the doors pressed in below the beltline edge
        (max(0.0, w - 0.0075 * s), hs),                      # 4 fender edge / beltline
    ]
    # hood and tail: bulged fender (5), slope down to the lower hood (6, 7), center (9)
    hood = [(0.80 * w, hs + 0.0015 * s), (0.62 * w, hs + 0.30 * (hm - hs)), (0.44 * w, hs + 0.80 * (hm - hs)),
            (0.25 * w, hm + 0.0008 * s), (0.0, hm)]
    # cabin: bottom of the window (5), bulged side window (6), top edge of the window (7), roof rail (8), center (9)
    cb, cr = cab_base(y), CAB_ROOF(y)
    dh = hm - hs                          # where the roof is low (the rear window) the upper points stay above the middle one
    cab = [(cb, hs + 0.002), (cb - 0.55 * (cb - cr) + 0.002, hs + 0.50 * dh), (cr + 0.0045, hm - min(0.0080, 0.25 * dh)),
           (cr, hm - min(0.0050, 0.15 * dh)), (0.0, hm)]
    inner = [(a[0] + g * (b[0] - a[0]), a[1] + g * (b[1] - a[1])) for a, b in zip(hood, cab)]
    return [(x, GROUND + h) for x, h in side + inner]

def stations():
    ys = [NOSE - (NOSE - 0.040) * (1 - math.cos(math.pi / 2 * k / 9)) for k in range(9)]   # dense at the nose
    n = 52 + MESH_PARAM % 7                                # step ~6 mm
    ys += [0.040 - (0.040 + 0.290) * k / n for k in range(n)]
    ys += [-0.290 + (-0.290 - TAIL) * (1 - math.cos(math.pi / 2 * k / 7)) * -1 for k in range(8)]   # dense at the tail
    return sorted(set(round(y, 6) for y in ys), reverse=True)

STATIONS = stations()
SHELL_MATERIALS = ['Paint', 'Glass']

def face_material(col, y):
    """Material of the strip col (0 = rocker panel ... 8 = roof center) between the stations centered at y."""
    # the cabin (strips 5-8) is a single zone: where there is glass and where there is paint (roof, pillars) is
    # decided by the window mask from make_livery.py (SPEC.md 6.4), so the windows have rounded corners
    # regardless of the mesh
    if col >= 5 and 0.002 > y > -0.242: return 'Glass'
    return 'Paint'                                                              # lights and grille = decals from the atlas

def build_body(arch_verts=48):
    bm = bmesh.new()
    rows = []
    for y in STATIONS:
        prof = profile(y)
        half = [bm.verts.new((x, y, z)) for x, z in prof]
        mirr = [bm.verts.new((-x, y, z)) for x, z in reversed(prof[:-1])]
        rows.append(half + mirr)          # 19 points from the right across the center to the left
    n = len(rows[0])
    for i in range(len(rows) - 1):
        yc = (STATIONS[i] + STATIONS[i + 1]) / 2
        for j in range(n - 1):
            col = j if j < 9 else n - 2 - j   # symmetric strip index 0..8
            f = bm.faces.new((rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]))
            f.material_index = SHELL_MATERIALS.index(face_material(col, yc))
    # flat faces close the loft at the nose and at the tail (a pinch to a point would make degenerate faces)
    cap_nose = bm.faces.new(rows[0][::-1]); cap_tail = bm.faces.new(rows[-1])
    for f in (cap_nose, cap_tail):
        f.material_index = SHELL_MATERIALS.index('Paint')
    # sharp lines (crease for subdivision): character line, fender edge, bottom of the windows, roof edge
    crease = bm.edges.layers.float.get('crease_edge') or bm.edges.layers.float.new('crease_edge')
    for i in range(len(rows) - 1):
        yc = (STATIONS[i] + STATIONS[i + 1]) / 2
        for j, c in ((2, 0.75 * smoothstep(0.03, -0.04, yc) * (1 - smoothstep(-0.22, -0.26, yc))),
                     (4, 0.45), (5, 0.6 * canopy(yc)), (7, 0.5 * canopy(yc))):
            for jj in (j, n - 1 - j):
                e = bm.edges.get((rows[i][jj], rows[i + 1][jj]))
                if e and c > 0.01: e[crease] = c
    for cap in (rows[0], rows[-1]):                                  # keep the end faces flat
        for k in range(len(cap) - 1):
            e = bm.edges.get((cap[k], cap[k + 1]))
            if e: e[crease] = 0.5
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    # normals: all faces have the same vertex order (row i -> i+1, column j -> j+1), so it is enough to flip the
    # whole shell at once, judged by the roof. Estimating "outward from the axis" per face failed in the valley of
    # the hood (the slope to the fender points toward the center) and solidify then pushed the shell outward.
    roof = max(bm.faces, key=lambda f: f.calc_center_median().z)
    if roof.normal.z < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.normal_update()
    me = bpy.data.meshes.new('Shell')
    bm.to_mesh(me)
    for name in SHELL_MATERIALS:
        me.materials.append(M[name])
    ob = bpy.data.objects.new('Shell', me)
    bpy.context.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = True
    sub = ob.modifiers.new('sub', 'SUBSURF'); sub.levels = 2; sub.render_levels = 2
    # thickness of the polycarbonate shell before the cutouts: a boolean on a closed solid is reliable
    so = ob.modifiers.new('shell', 'SOLIDIFY'); so.thickness = 0.0008; so.offset = -1; so.use_rim = True
    for k, ya in enumerate((0.0, -WHEELBASE)):                    # wheel arches
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0355, depth=0.07, vertices=arch_verts,
                                            location=(0, ya, 0.0), rotation=(0, math.pi / 2, 0))
        cyl = bpy.context.active_object; cyl.name = f'arch{k}'
        for side in (1, -1):
            c = cyl.copy(); c.data = cyl.data.copy(); c.location.x = side * 0.097   # from x = 0.062 outward (the hood inside stays)
            bpy.context.collection.objects.link(c); c.hide_render = True; c.hide_viewport = True
            bo = ob.modifiers.new(f'arch{k}{side}', 'BOOLEAN'); bo.operation = 'DIFFERENCE'; bo.object = c
            bo.solver = 'FLOAT'     # the EXACT solver made a false seam across the hood
        bpy.data.objects.remove(cyl)
    return ob

def vertices_in_wheels(ob):
    """Number of vertices of the finished (evaluated) shell that lie inside a wheel (the validator rejects those)."""
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh()
    n = 0
    for ya in (0.0, -WHEELBASE):
        for sx in (1, -1):
            for v in me.vertices:
                if abs(v.co.x - sx * HALF_TRACK) < CLASS['wheel_width'] / 2 and math.hypot(v.co.y - ya, v.co.z) < CLASS['wheel_radius']:
                    n += 1
    ev.to_mesh_clear()
    return n

# The FLOAT boolean solver sometimes fails on one arch (it then leaves the fender over the wheel), depending on the
# tessellation of the cutter. Try a few cutter tessellations until all four arches are cut cleanly.
for ARCH_VERTS in (48, 50, 64, 52, 56, 60):
    SHELL = build_body(ARCH_VERTS)
    bpy.context.view_layer.update()
    bad = vertices_in_wheels(SHELL)
    print('SHELL arch cutter with %d vertices: %d shell vertices inside wheels' % (ARCH_VERTS, bad))
    if bad == 0: break
    failed_mesh = SHELL.data
    bpy.data.objects.remove(SHELL)
    bpy.data.meshes.remove(failed_mesh)
else:
    sys.exit('ERROR: no arch cutter tessellation gave clean wheel arches')

def build_lip():
    """Front lip: a flat 3 mm strip in body color that is the lowest and foremost part of the car. It sticks out of the
    nose face to LIP_FRONT and a little to the sides; its top slopes down toward the rim (20 degrees), which also
    keeps the top face "outside" for the inside test of SPEC 6.5. Returns a mesh object with the shell's materials."""
    zb, zt = GROUND + 0.0085, GROUND + 0.0115
    rr, c = 0.018, (0.072, LIP_FRONT - 0.018)
    right = [(0.0795, 0.030), (0.0840, 0.040), (0.0875, 0.050)]
    right += [(c[0] + rr * math.cos(math.radians(a)), c[1] + rr * math.sin(math.radians(a))) for a in range(0, 90, 15)]
    outer = right + [(0.0, LIP_FRONT)] + [(-x, y) for x, y in reversed(right)]
    # the path runs counterclockwise seen from above (rear right, front, rear left); the outward normal is (dy, -dx)
    n = len(outer)
    bm = bmesh.new()
    P_t, P_b, Q_t, Q_b = [], [], [], []
    for i, (x, y) in enumerate(outer):
        a, b = outer[max(i - 1, 0)], outer[min(i + 1, n - 1)]
        tx, ty = b[0] - a[0], b[1] - a[1]; l = math.hypot(tx, ty)
        nx, ny = ty / l, -tx / l
        d = 0.005 + 0.011 * smoothstep(0.030, 0.045, y)
        qx, qy = x - nx * d, y - ny * d
        P_t.append(bm.verts.new((x, y, zt))); P_b.append(bm.verts.new((x, y, zb)))
        Q_t.append(bm.verts.new((qx, qy, zt + d * math.tan(math.radians(20))))); Q_b.append(bm.verts.new((qx, qy, zb)))
    for i in range(n - 1):
        k = i + 1
        bm.faces.new((P_t[i], P_t[k], Q_t[k], Q_t[i])); bm.faces.new((P_b[k], P_b[i], Q_b[i], Q_b[k]))
        bm.faces.new((P_b[i], P_b[k], P_t[k], P_t[i])); bm.faces.new((Q_t[i], Q_t[k], Q_b[k], Q_b[i]))
    bm.faces.new((P_b[0], P_t[0], Q_t[0], Q_b[0])); bm.faces.new((P_t[-1], P_b[-1], Q_b[-1], Q_t[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new('Lip'); bm.to_mesh(me); bm.free()
    for name in SHELL_MATERIALS: me.materials.append(M[name])
    for p in me.polygons: p.use_smooth = False
    ob = bpy.data.objects.new('Lip', me); bpy.context.collection.objects.link(ob)
    return ob

# bake the modifiers of the shell and add the lip to the same mesh: one painted object 'Shell' (identity transform)
bpy.ops.object.select_all(action='DESELECT')
SHELL.select_set(True); bpy.context.view_layer.objects.active = SHELL
bpy.ops.object.convert(target='MESH')
LIP = build_lip()
bpy.ops.object.select_all(action='DESELECT')
LIP.select_set(True); SHELL.select_set(True); bpy.context.view_layer.objects.active = SHELL
bpy.ops.object.join()
SHELL = bpy.context.active_object; SHELL.name = 'Shell'; SHELL.data.name = 'Shell'
bpy.context.view_layer.update()
print('SHELL triangles about', sum(len(p.vertices) - 2 for p in SHELL.data.polygons))
SHELL_TREE = BVHTree.FromObject(SHELL, bpy.context.evaluated_depsgraph_get())

def shell_top(x, y):
    """Height (z) of the outer surface of the finished shell at (x, y) seen from above, or None."""
    hit = SHELL_TREE.ray_cast(Vector((x, y, 0.3)), Vector((0, 0, -1)))
    return hit[0].z if hit[0] is not None else None

def shell_inner(x, y):
    """Height (z) of the inner surface of the finished shell at (x, y): the second hit of a ray from above."""
    top = shell_top(x, y)
    if top is None: return None
    hit = SHELL_TREE.ray_cast(Vector((x, y, top - 0.0002)), Vector((0, 0, -1)))
    return hit[0].z if hit[0] is not None else None

def plate(name, outline, z0, z1, material, axis='z'):
    """Plate from an outline (list of 2D points) extruded between z0 and z1 along the axis ('z': outline x,y; 'x': outline y,z; 'y': outline x,z)."""
    bm = bmesh.new()
    def v(p, d):   # 'y': outline x,z
        return (p[0], p[1], d) if axis == 'z' else (d, p[0], p[1]) if axis == 'x' else (p[0], d, p[1])
    lo = [bm.verts.new(v(p, z0)) for p in outline]
    hi = [bm.verts.new(v(p, z1)) for p in outline]
    bm.faces.new(lo[::-1]); bm.faces.new(hi)
    for i in range(len(outline)):
        k = (i + 1) % len(outline)
        bm.faces.new((lo[i], lo[k], hi[k], hi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); me.materials.append(M[material])
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    return o

def finish(bm, name, material, smooth=False):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.materials.append(M[material])
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    for p in me.polygons: p.use_smooth = smooth
    return o

def box(name, center, size, material):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((center[0] + v.co.x * size[0], center[1] + v.co.y * size[1], center[2] + v.co.z * size[2]))
    return finish(bm, name, material)

def cyl(name, p0, p1, r, material, n=20, r1=None):
    """Cylinder (or truncated cone) between the points p0 and p1."""
    p0, p1 = Vector(p0), Vector(p1)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=n, radius1=r, radius2=r if r1 is None else r1, depth=(p1 - p0).length)
    rot = (p1 - p0).to_track_quat('Z', 'Y').to_matrix().to_4x4()
    for v in bm.verts:
        v.co = (p0 + p1) / 2 + rot @ v.co
    return finish(bm, name, material, smooth=True)

POSTS = ((0.035, 0.019), (0.026, -0.260))      # body posts (x, y): out of the hood and out of the rear deck
POST_OUT = 0.012                                # how far a post sticks out of the shell

def build_chassis():
    """Simplified touring car chassis: carbon deck, foam bumper, shock towers, shocks, arms, driveshafts, battery
    along the left side, motor with a pinion at the right rear, speed controller, servo, and body posts with
    clips. Visual only - the physics knows nothing about it."""
    P = []
    zc = GROUND + 0.0062                      # bottom of the deck above the carpet
    out = [(0.030, 0.040), (0.044, 0.012), (0.044, -0.270), (0.032, -0.296)]
    P.append(plate('Deck', out + [(-x, y) for x, y in reversed(out)], zc, zc + 0.0022, 'Carbon'))
    P.append(plate('TopDeck', [(0.007, -0.012), (0.007, -0.250), (-0.007, -0.250), (-0.007, -0.012)],
                   zc + 0.030, zc + 0.032, 'Carbon'))
    ys = [0.030 + (NOSE - 0.012 - 0.030) * k / 12 for k in range(13)]          # the foam bumper follows the nose
    right = [(plan_w(y) * 0.86, y) for y in ys]
    P.append(plate('Bumper', [(0.0, 0.030)] + right + [(-x, y) for x, y in reversed(right)], zc + 0.002, zc + 0.020, 'Foam'))
    for k, ya in enumerate((0.0, -WHEELBASE)):
        fr = 1 if k == 0 else -1
        yt = ya + fr * 0.014                                                    # shock tower in front of / behind the axle
        th = 0.019 if k == 0 else 0.036                                         # the front tower has to fit under the hood
        tower = [(-0.046, th), (0.046, th), (0.050, th - 0.010), (0.026, -0.006), (-0.026, -0.006), (-0.050, th - 0.010)]
        P.append(plate(f'Tower{k}', tower, yt - 0.0015, yt + 0.0015, 'Carbon', axis='y'))
        P.append(box(f'Bulk{k}', (0, ya, zc + 0.012), (0.050, 0.030, 0.020), 'Black'))
        for sx in (1, -1):
            P.append(box(f'Arm{k}{sx}', (sx * 0.048, ya, -0.014), (0.050, 0.030, 0.005), 'Black'))
            P.append(cyl(f'Shaft{k}{sx}', (sx * 0.022, ya, 0), (sx * 0.070, ya, 0), 0.0022, 'Alu', 10))
            lo, hi = Vector((sx * 0.060, yt - fr * 0.004, -0.012)), Vector((sx * 0.041, yt - fr * 0.004, th - 0.005))
            P.append(cyl(f'Shock{k}{sx}', lo, hi, 0.0048, 'MotorCan', 14))
            P.append(cyl(f'Spring{k}{sx}', lo + (hi - lo) * 0.12, lo + (hi - lo) * 0.72, 0.0068, 'Spring', 14))
    # electronics: battery on the left, motor at the right rear, the speed controller and the servo in front of it
    P.append(box('Battery', (-0.0245, -0.128, zc + 0.0022 + 0.0115), (0.047, 0.138, 0.023), 'Battery'))
    P.append(box('BatLabel', (-0.0245, -0.128, zc + 0.0022 + 0.0232), (0.036, 0.090, 0.0006), 'BatLabel'))
    P.append(cyl('Motor', (0.008, -0.196, zc + 0.022), (0.060, -0.196, zc + 0.022), 0.018, 'MotorCan', 28))
    P.append(cyl('MotorEnd', (0.060, -0.196, zc + 0.022), (0.064, -0.196, zc + 0.022), 0.0165, 'Alu', 28))
    P.append(cyl('Spur', (0.002, -0.222, zc + 0.026), (0.005, -0.222, zc + 0.026), 0.023, 'Gear', 36))
    P.append(box('Esc', (0.026, -0.128, zc + 0.012), (0.034, 0.036, 0.019), 'Black'))
    P.append(box('EscFan', (0.026, -0.128, zc + 0.024), (0.026, 0.026, 0.006), 'Alu'))
    P.append(box('Servo', (0.022, -0.052, zc + 0.014), (0.021, 0.041, 0.024), 'Black'))
    P.append(box('Receiver', (0.026, -0.090, zc + 0.008), (0.026, 0.024, 0.012), 'Anod'))
    # dark wheel-well walls: two flat black rings per wheel (one just inside the side wall of the shell, one deeper)
    # fill the gap between the tire and the arch cut, so that the gap shows a dark wall and not the inside of the
    # shell (light gray when lit)
    for ya in (0.0, -WHEELBASE):
        for sx in (1, -1):
            for xr, r0 in ((0.0655, 0.028), (0.0850, 0.0322)):
                bm = bmesh.new()
                r1, steps = 0.0368, 72
                a0 = math.asin(-0.0215 / r1)                                    # the ring stops at the bottom edge of the shell
                ring = []
                for k in range(steps + 1):
                    an = a0 + (math.pi - 2 * a0) * k / steps
                    ring.append([bm.verts.new((sx * xr, ya + r * math.cos(an), r * math.sin(an))) for r in (r0, r1)])
                for k in range(steps):
                    bm.faces.new((ring[k][0], ring[k][1], ring[k + 1][1], ring[k + 1][0]))
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                for f in bm.faces:                                              # face outward (away from the center line)
                    if f.normal.x * sx < 0: f.normal_flip()
                P.append(finish(bm, f'WellWall{ya:.2f}{sx}{xr}', 'Black'))
    for x, y in POSTS:                                                          # body posts with clips
        for sx in (1, -1):
            top = shell_top(sx * x, y)                                          # the posts stick out of the shell
            P.append(cyl(f'Post{y:.2f}{sx}', (sx * x, y, zc), (sx * x, y, top + POST_OUT), 0.0028, 'Black', 12))
            P.append(cyl(f'Clip{y:.2f}{sx}', (sx * x - 0.008, y, top + POST_OUT - 0.0035), (sx * x + 0.008, y, top + POST_OUT - 0.0035),
                         0.0007, 'Alu', 6))
    # clearance of the hardware under the shell, measured on the finished shell: every vertex that is not part of a
    # body post or a clip must stay below the inner surface of the shell
    worst = (9.0, None)
    for o in P:
        if o.name.startswith(('Post', 'Clip')): continue
        for v in o.data.vertices:
            inner = shell_inner(v.co.x, v.co.y)
            if inner is not None and inner - v.co.z < worst[0]:
                worst = (inner - v.co.z, (o.name, round(v.co.x, 4), round(v.co.y, 4), round(v.co.z, 4)))
    print('CHASSIS minimum clearance below the shell: %.1f mm at %s' % (worst[0] * 1000, worst[1]))
    bpy.ops.object.select_all(action='DESELECT')
    for o in P: o.select_set(True)
    bpy.context.view_layer.objects.active = P[0]
    bpy.ops.object.join()
    ch = bpy.context.active_object; ch.name = 'Chassis'; ch.data.name = 'Chassis'
    return ch

def fillet(poly, radii, n=6):
    """Round the corners of a closed polygon: each corner is replaced by a quadratic curve that starts and ends
    radii[i] before the corner (limited to a third of the adjacent edges)."""
    out = []
    for i, p in enumerate(poly):
        a, c = Vector(poly[i - 1]), Vector(poly[(i + 1) % len(poly)])
        p = Vector(p)
        da, dc = a - p, c - p
        r = min(radii[i], da.length / 3, dc.length / 3)
        if r < 1e-6:
            out.append((p.x, p.y)); continue
        p0, p1 = p + da.normalized() * r, p + dc.normalized() * r
        for k in range(n + 1):
            t = k / n
            q = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p + t * t * p1
            out.append((q.x, q.y))
    return out

def build_aero():
    """Full-width wing (off-white Paint2): a small, almost flat, slightly cambered blade of 43 mm chord and 1 mm
    thickness with a 3 mm gurney strip on the trailing edge, small rounded end plates, and two wide posts (MountGreen)
    from the rear deck up to the underside of the blade. No splitter and no mirrors."""
    parts = []
    y0, c = -0.283, 0.043                          # leading edge and chord of the blade
    z_le, z_te, camber, th = 0.0600, 0.0660, 0.0025, 0.0005   # mean line at the edges, bulge, half thickness
    def mean(t): return z_le + (z_te - z_le) * t + camber * math.sin(math.pi * t)
    ts = [k / 16 for k in range(17)]
    gurney, gt = 0.003, 0.001                      # height and thickness of the gurney strip
    top = [(y0 - c * t, mean(t) + th) for t in ts]
    top += [(y0 - c, mean(1) + th + gurney), (y0 - c + gt, mean(1) + th + gurney), (y0 - c + gt, mean(1 - gt / c) + th)]
    bot = [(y0 - c * t, mean(t) - th) for t in reversed(ts)]
    span = 0.0935
    parts.append(plate('Wing', top + bot, -span, span, 'Paint2', axis='x'))
    # end plates: small rectangles with rounded corners, 48 mm long and 20 mm high, centered on the blade
    ye0, ye1, ze0, ze1 = y0 + 0.0025, y0 - c - 0.0025, 0.0525, 0.0725
    endp = fillet([(ye0, ze0), (ye1, ze0), (ye1, ze1), (ye0, ze1)], [0.004] * 4)
    for sx in (1, -1):
        parts.append(plate(f'WingPlate{"L" if sx > 0 else "R"}', endp, sx * span - 0.0007, sx * span + 0.0007, 'Paint2', axis='x'))
    # two wide posts: each is a prism whose bottom follows the deck (3 mm sunk in) and whose top ends in the blade
    bm = bmesh.new()
    ya, yb, xc, xw = -0.291, -0.302, 0.050, 0.0053
    ysamp = [ya + (yb - ya) * k / 8 for k in range(9)]
    def low(y):                                    # underside of the blade (the posts end 0.3 mm inside it)
        return mean((y0 - y) / c) - th + 0.0003
    for sx in (1, -1):
        base = [(y, shell_top(sx * xc, y) - 0.003) for y in ysamp]
        tp = [(y, low(y)) for y in reversed(ysamp)]
        outline = base + tp
        lo = [bm.verts.new((sx * xc - xw, p[0], p[1])) for p in outline]
        hi = [bm.verts.new((sx * xc + xw, p[0], p[1])) for p in outline]
        bm.faces.new(lo[::-1]); bm.faces.new(hi)
        for i in range(len(outline)):
            k = (i + 1) % len(outline)
            bm.faces.new((lo[i], lo[k], hi[k], hi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    parts.append(finish(bm, 'WingMounts', 'MountGreen'))
    # the blade must clear the deck: lowest gap between the lower side of the blade and the shell across the span
    gap = min(mean(t) - th - shell_top(x / 1000.0, y0 - c * t)
              for t in ts for x in range(-90, 91, 10) if shell_top(x / 1000.0, y0 - c * t) is not None)
    print('WING minimum gap above the shell: %.1f mm, blade top at the trailing edge %.1f mm, with the gurney %.1f mm (z)'
          % (gap * 1000, (mean(1) + th) * 1000, (mean(1) + th + gurney) * 1000))
    return parts

def build_wheel():
    """Touring car wheel: a smooth tire with a square profile on a white solid disc with a nut."""
    R, RIM, W = CLASS['wheel_radius'], 0.0258, CLASS['wheel_width']
    def spin(name, pts, material):
        bm = bmesh.new()
        vs = [bm.verts.new((x, 0, r)) for x, r in pts]
        es = [bm.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
        bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(1, 0, 0), angle=2 * math.pi, steps=64, use_duplicate=False)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return finish(bm, name, material, smooth=True)
    prof = []
    for k in range(25):    # superellipse: flat tread, rounded shoulders, sidewall down to the rim
        a = math.pi * k / 24
        c = math.cos(a)
        prof.append((-W / 2 * math.copysign(abs(c) ** 0.45, c), RIM - 0.0006 + (R - RIM + 0.0006) * math.sin(a) ** 0.45))
    parts = [spin('Tire', prof, 'Tire')]
    # disc: the outer side of the wheel = -X (outward for left wheels); rim lip, slightly dished solid disc, hub
    disk = [(W * 0.46, RIM - 0.0012), (-W * 0.47, RIM), (-W * 0.47, RIM - 0.0018), (-W * 0.40, RIM - 0.0036),
            (-W * 0.31, 0.0100), (-W * 0.36, 0.0074), (-W * 0.36, 0.0)]
    parts.append(spin('Rim', disk, 'Rim'))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.0033, depth=0.004, vertices=6, location=(-W * 0.36 - 0.0015, 0, 0), rotation=(0, math.pi / 2, 0))
    nut = bpy.context.active_object; nut.name = 'Nut'; nut.data.materials.append(M['Nut']); parts.append(nut)
    return parts

def export(objs, name):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(filepath=f'{OUT}/{name}', export_format='GLB', use_selection=True,
                              export_apply=True, export_yup=True)

aero = build_aero()
chassis = build_chassis()
export([SHELL, chassis] + aero, BODY_FILE)
wheel = build_wheel()
for o in wheel: o.location.y -= 0.0; o.location.x += 0.0
export(wheel, WHEEL_FILE)

if PREVIEW:   # preview to check the shape: <preview>_side/_front/_rear/_top.png
    for o in wheel: o.hide_render = True
    for ya in (0.0, -WHEELBASE):
        for side in (1, -1):
            for o in wheel:
                c = o.copy(); c.data = o.data; bpy.context.collection.objects.link(c)
                c.hide_render = False; c.location = Vector((side * HALF_TRACK + o.location.x * (-side), ya + o.location.y, o.location.z))
                if side < 0: c.rotation_euler.z += math.pi
    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    bpy.context.scene.camera = cam
    bpy.ops.object.light_add(type='SUN', rotation=(0.6, 0.2, 0.8)); bpy.context.active_object.data.energy = 4
    bpy.ops.mesh.primitive_plane_add(size=3, location=(0, 0, GROUND))
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'; sc.display.shading.color_type = 'MATERIAL'
    sc.display.shading.show_shadows = True; sc.display.shading.show_cavity = True
    base = PREVIEW[:-4] if PREVIEW.endswith('.png') else PREVIEW
    views = {   # side view from the left, orthographic (0.377 mm/px, front axle at x = 293 px, bottom edge of the side at y = 492 px)
        'side': dict(loc=(-1.0, -0.1157, GROUND + 0.0824), ortho=0.4524, rot=(math.pi / 2, 0, -math.pi / 2), res=(1200, 600)),
        'front': dict(loc=(-0.42, 0.36, 0.16), look=(0, -0.12, -0.005), res=(1200, 700)),
        'rear': dict(loc=(0.40, -0.60, 0.20), look=(0, -0.12, 0.0), res=(1200, 700)),
        'top': dict(loc=(0, -0.12, 1.0), ortho=0.50, rot=(0, 0, 0), res=(700, 1000)),
    }
    for name, v in views.items():
        cam.location = v['loc']
        if 'ortho' in v:
            cam.data.type = 'ORTHO'; cam.data.ortho_scale = v['ortho']; cam.rotation_euler = v['rot']
        else:
            cam.data.type = 'PERSP'; cam.data.lens = 55
            cam.rotation_euler = (Vector(v['look']) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        sc.render.resolution_x, sc.render.resolution_y = v['res']
        sc.render.filepath = f'{base}_{name}.png'
        bpy.ops.render.render(write_still=True)
