"""3D traffic models for the AI racing harness (mixed traffic).

Every traffic vehicle is a real 3D model rendered by Panda3D:
  yellow_car  MetaDrive "130" car, painted yellow (the original traffic car)
  box_truck   MetaDrive "truck" model (cab + box body)
  bicycle     MetaDrive "bicycle" model
  pedestrian  MetaDrive "pedestrian" model (a person)
  semi        built here: tractor cab + long box trailer, 3 axles
  pickup      built here: cab + open cargo bed
  motorcycle  built here: two inline wheels, tank, seat, rider with helmet

Model convention (same as the existing cars): forward is +Y, up is +Z, ground z=0.
"""
import math
import os

from panda3d.core import (
    Filename,
    MaterialAttrib,
    TextureAttrib,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    Vec4,
)

TRAFFIC_TYPES = ("yellow_car", "box_truck", "semi", "pickup", "motorcycle", "bicycle", "pedestrian")

TRAFFIC_LABELS = {
    "yellow_car": "Yellow car",
    "box_truck": "Box truck",
    "semi": "Semi truck",
    "pickup": "Pickup truck",
    "motorcycle": "Motorcycle",
    "bicycle": "Bicycle",
    "pedestrian": "Person",
}

# Collision footprint (metres) of each traffic type: length along travel, width across.
TRAFFIC_SIZE = {
    "yellow_car": (4.5, 1.9),
    "box_truck": (5.9, 2.5),
    "semi": (15.5, 2.6),
    "pickup": (5.3, 2.1),
    "motorcycle": (2.2, 0.9),
    "bicycle": (1.8, 0.7),
    "pedestrian": (0.7, 1.6),
}


# ---------------------------------------------------------------- mesh helpers
def _geom(name, verts, norms, tris, color):
    fmt = GeomVertexFormat.getV3n3()
    vd = GeomVertexData(name, fmt, Geom.UHStatic)
    vd.setNumRows(len(verts))
    vw = GeomVertexWriter(vd, "vertex")
    nw = GeomVertexWriter(vd, "normal")
    for v, n in zip(verts, norms):
        vw.addData3f(*v)
        nw.addData3f(*n)
    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in tris:
        prim.addVertices(a, b, c)
    g = Geom(vd)
    g.addPrimitive(prim)
    gn = GeomNode(name)
    gn.addGeom(g)
    np_ = NodePath(gn)
    np_.setColor(*color)
    return np_


def make_box(name, sx, sy, sz, color, center=(0.0, 0.0, 0.0)):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    cx, cy, cz = center
    faces = [
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
        ((0, -1, 0), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (hx, -hy, hz)]),
        ((0, 1, 0), [(-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((1, 0, 0), [(hx, hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (-hx, -hy, hz)]),
    ]
    verts, norms, tris = [], [], []
    for n, pts in faces:
        i = len(verts)
        for p in pts:
            verts.append((p[0] + cx, p[1] + cy, p[2] + cz))
            norms.append(n)
        tris += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    return _geom(name, verts, norms, tris, color)


def make_cylinder(name, radius, length, color, axis="x", segs=20, center=(0.0, 0.0, 0.0), r2=None):
    """Cylinder (or truncated cone if r2 given) centred at center, along axis."""
    r2 = radius if r2 is None else r2
    hl = length * 0.5
    verts, norms, tris = [], [], []

    def put(a, l, r):
        c, s = math.cos(a), math.sin(a)
        if axis == "x":
            return (l, r * c, r * s), (0.0, c, s)
        if axis == "y":
            return (r * c, l, r * s), (c, 0.0, s)
        return (r * c, r * s, l), (c, s, 0.0)

    for k in range(segs):
        a0 = 2 * math.pi * k / segs
        a1 = 2 * math.pi * (k + 1) / segs
        p0, n0 = put(a0, -hl, radius)
        p1, n1 = put(a1, -hl, radius)
        p2, n2 = put(a1, hl, r2)
        p3, n3 = put(a0, hl, r2)
        i = len(verts)
        verts += [p0, p1, p2, p3]
        norms += [n0, n1, n2, n3]
        tris += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    # caps
    for l, r, sgn in ((-hl, radius, -1.0), (hl, r2, 1.0)):
        cap_n = {"x": (sgn, 0, 0), "y": (0, sgn, 0), "z": (0, 0, sgn)}[axis]
        ci = len(verts)
        cpos = {"x": (l, 0, 0), "y": (0, l, 0), "z": (0, 0, l)}[axis]
        verts.append(cpos)
        norms.append(cap_n)
        for k in range(segs):
            a = 2 * math.pi * k / segs
            p, _ = put(a, l, r)
            verts.append(p)
            norms.append(cap_n)
        for k in range(segs):
            a = ci + 1 + k
            b = ci + 1 + (k + 1) % segs
            tris.append((ci, a, b) if sgn > 0 else (ci, b, a))
    cx, cy, cz = center
    node = _geom(name, verts, norms, tris, color)
    node.setPos(cx, cy, cz)
    return node


def make_sphere(name, radius, color, center=(0.0, 0.0, 0.0), scale=(1, 1, 1), rings=10, segs=16):
    verts, norms, tris = [], [], []
    for i in range(rings + 1):
        v = math.pi * i / rings
        for j in range(segs + 1):
            u = 2 * math.pi * j / segs
            n = (math.sin(v) * math.cos(u), math.sin(v) * math.sin(u), math.cos(v))
            verts.append(tuple(radius * c for c in n))
            norms.append(n)
    for i in range(rings):
        for j in range(segs):
            a = i * (segs + 1) + j
            b = a + segs + 1
            tris += [(a, b, a + 1), (a + 1, b, b + 1)]
    node = _geom(name, verts, norms, tris, color)
    node.setPos(*center)
    node.setScale(*scale)
    node.setTwoSided(True)
    return node


def _wheel(parent, x, y, radius, width, name="wheel"):
    """Black tire with a lighter rim, axle along X."""
    tire = make_cylinder(name, radius, width, (0.06, 0.06, 0.07, 1.0), axis="x", segs=22, center=(x, y, radius))
    tire.reparentTo(parent)
    rim = make_cylinder(name + "_rim", radius * 0.55, width + 0.02, (0.62, 0.63, 0.66, 1.0), axis="x", segs=16,
                        center=(x, y, radius))
    rim.reparentTo(parent)
    return tire


# ---------------------------------------------------------------- built models
def build_pickup(root):
    body = (0.16, 0.34, 0.62, 1.0)
    dark = (0.08, 0.09, 0.11, 1.0)
    glass = (0.20, 0.30, 0.42, 1.0)
    # chassis + lower body
    make_box("pk_lower", 1.95, 5.2, 0.55, body, (0, 0.0, 0.72)).reparentTo(root)
    # hood
    make_box("pk_hood", 1.85, 1.55, 0.30, body, (0, 1.80, 1.12)).reparentTo(root)
    # cab
    make_box("pk_cab", 1.80, 1.55, 0.78, body, (0, 0.30, 1.62)).reparentTo(root)
    make_box("pk_windshield", 1.62, 0.06, 0.62, glass, (0, 1.06, 1.66)).reparentTo(root)
    make_box("pk_rearwin", 1.62, 0.06, 0.55, glass, (0, -0.47, 1.66)).reparentTo(root)
    for sx in (-1, 1):
        make_box("pk_sidewin", 0.05, 1.25, 0.52, glass, (sx * 0.90, 0.30, 1.68)).reparentTo(root)
    # open cargo bed: floor + side walls + tailgate
    make_box("pk_bedfloor", 1.80, 2.05, 0.10, dark, (0, -1.55, 1.02)).reparentTo(root)
    for sx in (-1, 1):
        make_box("pk_bedside", 0.10, 2.05, 0.50, body, (sx * 0.92, -1.55, 1.25)).reparentTo(root)
    make_box("pk_tailgate", 1.90, 0.10, 0.50, body, (0, -2.55, 1.25)).reparentTo(root)
    # bumpers, grille, lights
    make_box("pk_fbump", 2.0, 0.18, 0.25, (0.55, 0.56, 0.58, 1), (0, 2.62, 0.62)).reparentTo(root)
    make_box("pk_grille", 1.2, 0.05, 0.30, dark, (0, 2.60, 1.05)).reparentTo(root)
    for sx in (-1, 1):
        make_box("pk_hl", 0.36, 0.05, 0.20, (0.98, 0.96, 0.80, 1), (sx * 0.70, 2.59, 1.08)).reparentTo(root)
        make_box("pk_tl", 0.18, 0.05, 0.30, (0.80, 0.08, 0.06, 1), (sx * 0.88, -2.61, 1.05)).reparentTo(root)
        make_box("pk_mirror", 0.22, 0.10, 0.16, dark, (sx * 1.02, 0.95, 1.55)).reparentTo(root)
    for x in (-0.92, 0.92):
        for y in (1.65, -1.65):
            _wheel(root, x, y, 0.42, 0.30)


def build_semi(root):
    cab = (0.70, 0.08, 0.08, 1.0)
    trailer = (0.88, 0.89, 0.91, 1.0)
    dark = (0.08, 0.09, 0.11, 1.0)
    glass = (0.20, 0.30, 0.42, 1.0)
    chrome = (0.70, 0.72, 0.75, 1.0)
    # ---- trailer (rear) ----
    make_box("sm_trailer", 2.55, 11.6, 2.75, trailer, (0, -1.95, 2.45)).reparentTo(root)
    make_box("sm_trailerstripe", 2.57, 11.62, 0.22, (0.15, 0.30, 0.65, 1), (0, -1.95, 1.55)).reparentTo(root)
    make_box("sm_trailerdoors", 2.40, 0.05, 2.55, (0.78, 0.79, 0.82, 1), (0, -7.77, 2.45)).reparentTo(root)
    make_box("sm_skirt", 2.2, 0.25, 0.55, dark, (0, -4.2, 0.80)).reparentTo(root)
    # ---- tractor ----
    make_box("sm_frame", 1.0, 6.2, 0.30, dark, (0, 4.6, 0.75)).reparentTo(root)
    # hood (conventional long nose)
    make_box("sm_hood", 2.05, 1.75, 0.95, cab, (0, 6.75, 1.45)).reparentTo(root)
    make_box("sm_grille", 1.55, 0.08, 0.80, chrome, (0, 7.64, 1.40)).reparentTo(root)
    make_box("sm_fbump", 2.35, 0.22, 0.35, chrome, (0, 7.72, 0.70)).reparentTo(root)
    for sx in (-1, 1):
        make_box("sm_hl", 0.30, 0.06, 0.22, (0.98, 0.96, 0.80, 1), (sx * 0.85, 7.64, 1.05)).reparentTo(root)
    # cab + sleeper
    make_box("sm_cab", 2.40, 2.90, 2.05, cab, (0, 4.45, 2.35)).reparentTo(root)
    make_box("sm_roof", 2.30, 2.70, 0.18, cab, (0, 4.45, 3.45)).reparentTo(root)
    make_box("sm_windshield", 2.10, 0.06, 0.85, glass, (0, 5.91, 2.75)).reparentTo(root)
    for sx in (-1, 1):
        make_box("sm_sidewin", 0.05, 1.05, 0.75, glass, (sx * 1.21, 5.25, 2.75)).reparentTo(root)
        make_box("sm_mirror", 0.12, 0.18, 0.55, dark, (sx * 1.38, 5.85, 2.55)).reparentTo(root)
        # exhaust stacks
        make_cylinder("sm_stack", 0.11, 2.6, chrome, axis="z", segs=12, center=(sx * 1.22, 3.15, 2.75)).reparentTo(root)
        # fuel tanks
        make_cylinder("sm_tank", 0.33, 1.5, chrome, axis="y", segs=16, center=(sx * 1.05, 3.75, 0.85)).reparentTo(root)
    # fifth wheel gap plate
    make_box("sm_deck", 2.2, 1.2, 0.12, dark, (0, 2.6, 1.15)).reparentTo(root)
    # wheels: steer axle, tandem drive axles, tandem trailer axles
    for x in (-1.05, 1.05):
        _wheel(root, x, 6.75, 0.52, 0.32)
    for x in (-1.0, 1.0):
        for y in (3.05, 1.75):
            _wheel(root, x * 1.02, y, 0.52, 0.55)
        for y in (-5.9, -7.1):
            _wheel(root, x * 1.02, y, 0.52, 0.55)


def _beam(parent, name, p0, p1, thick, color):
    """Box spanning from p0 to p1 (used for limbs, forks)."""
    import math as _m
    dx, dy, dz = (p1[i] - p0[i] for i in range(3))
    length = _m.sqrt(dx * dx + dy * dy + dz * dz) or 1e-6
    node = make_box(name, thick, length, thick, color)
    node.reparentTo(parent)
    node.setPos((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5)
    node.lookAt(p1[0], p1[1], p1[2])
    return node


def build_motorcycle(root):
    black = (0.07, 0.07, 0.08, 1.0)
    red = (0.78, 0.10, 0.08, 1.0)
    chrome = (0.72, 0.74, 0.77, 1.0)
    # wheels inline along Y
    for y in (0.78, -0.78):
        make_cylinder("mc_tire", 0.33, 0.13, black, axis="x", segs=24, center=(0, y, 0.33)).reparentTo(root)
        make_cylinder("mc_rim", 0.19, 0.14, chrome, axis="x", segs=12, center=(0, y, 0.33)).reparentTo(root)
        make_cylinder("mc_hub", 0.05, 0.16, black, axis="x", segs=8, center=(0, y, 0.33)).reparentTo(root)
    # frame, engine, belly pan
    make_box("mc_engine", 0.36, 0.52, 0.40, (0.32, 0.33, 0.35, 1), (0, 0.02, 0.46)).reparentTo(root)
    make_box("mc_belly", 0.28, 1.1, 0.10, black, (0, -0.05, 0.27)).reparentTo(root)
    # fuel tank, seat, tail
    make_box("mc_tank", 0.38, 0.58, 0.26, red, (0, 0.26, 0.80)).reparentTo(root)
    make_box("mc_seat", 0.32, 0.58, 0.10, black, (0, -0.32, 0.78)).reparentTo(root)
    make_box("mc_tail", 0.26, 0.36, 0.14, red, (0, -0.76, 0.72)).reparentTo(root)
    make_box("mc_taillight", 0.14, 0.04, 0.08, (0.9, 0.1, 0.05, 1), (0, -0.95, 0.72)).reparentTo(root)
    # front forks from axle up to the triple clamp, headlight
    for sx in (-1, 1):
        _beam(root, "mc_fork", (sx * 0.09, 0.78, 0.33), (sx * 0.09, 0.60, 0.98), 0.05, chrome)
    make_cylinder("mc_head", 0.11, 0.10, (0.98, 0.96, 0.80, 1), axis="y", segs=14, center=(0, 0.70, 0.86)).reparentTo(root)
    make_cylinder("mc_bars", 0.022, 0.70, black, axis="x", segs=8, center=(0, 0.54, 1.02)).reparentTo(root)
    for sx in (-1, 1):
        make_cylinder("mc_grip", 0.03, 0.12, (0.2, 0.2, 0.2, 1), axis="x", segs=8, center=(sx * 0.31, 0.54, 1.02)).reparentTo(root)
    # exhaust
    make_cylinder("mc_exhaust", 0.045, 0.85, chrome, axis="y", segs=10, center=(0.20, -0.42, 0.34)).reparentTo(root)

    # ---- rider, seated and leaning slightly forward ----
    suit = (0.12, 0.14, 0.20, 1.0)
    pants = (0.10, 0.10, 0.12, 1.0)
    helmet = (0.95, 0.80, 0.10, 1.0)
    make_box("mc_hips", 0.34, 0.32, 0.18, pants, (0, -0.34, 0.90)).reparentTo(root)
    _beam(root, "mc_torso", (0, -0.32, 0.92), (0, -0.12, 1.36), 0.34, suit)
    for sx in (-1, 1):
        # thigh from hip forward-down to knee, shin down to the foot peg
        _beam(root, "mc_thigh", (sx * 0.15, -0.34, 0.88), (sx * 0.22, 0.02, 0.66), 0.13, pants)
        _beam(root, "mc_shin", (sx * 0.22, 0.02, 0.66), (sx * 0.23, -0.14, 0.36), 0.11, pants)
        make_box("mc_boot", 0.11, 0.26, 0.10, black, (sx * 0.23, -0.08, 0.32)).reparentTo(root)
        # arm from shoulder forward-down to the grip
        _beam(root, "mc_arm", (sx * 0.21, -0.14, 1.30), (sx * 0.31, 0.52, 1.03), 0.10, suit)
    # neck + helmet with dark visor facing forward (+Y)
    make_cylinder("mc_neck", 0.06, 0.10, (0.80, 0.60, 0.48, 1), axis="z", segs=8, center=(0, -0.10, 1.40)).reparentTo(root)
    make_sphere("mc_helmet", 0.16, helmet, (0, -0.08, 1.54), scale=(1.0, 1.08, 1.0)).reparentTo(root)
    make_box("mc_visor", 0.22, 0.05, 0.08, (0.05, 0.05, 0.08, 1), (0, 0.08, 1.55)).reparentTo(root)



# The MetaDrive bicycle stores its colours as glTF PBR base colours, which the
# fixed-function pipeline ignores (it would render plain white). Bake them into node colours.
BICYCLE_COLORS = {
    "Bicycle-Body": (0.12, 0.10, 0.10, 1.0),
    "Bicycle-Iron": (0.42, 0.42, 0.42, 1.0),
    "Bicycle-Tire": (0.10, 0.10, 0.10, 1.0),
    "Bicycle-Gear": (0.55, 0.55, 0.57, 1.0),
    "Bicycle-Pedal": (0.06, 0.06, 0.06, 1.0),
    "Bicycle-Chain": (0.20, 0.20, 0.20, 1.0),
    "Bicycle-HandleBars": (0.45, 0.36, 0.20, 1.0),
    "Bicycle-Seat": (0.10, 0.05, 0.03, 1.0),
}


def _paint_bicycle(m):
    for g in m.findAllMatches("**/+GeomNode"):
        name = g.getName()
        col = None
        for key, c in BICYCLE_COLORS.items():
            if name.endswith(key + "_0") or ("_" + key + "_") in name:
                col = c
                break
        if col is None:
            col = (0.35, 0.35, 0.36, 1.0)
        if "Spokes" in name:
            col = (0.70, 0.70, 0.72, 1.0)
        g.setColor(*col, 1)


# ---------------------------------------------------------------- asset models
def _load(loader, models_dir, rel):
    return loader.loadModel(Filename.fromOsSpecific(os.path.join(models_dir, rel)))


def _fit(node, root, scale, heading=0.0):
    """Put node under root, scale it, rotate heading, centre it on x/y and sit it on z=0."""
    holder = root.attachNewNode("fit")
    node.reparentTo(holder)
    holder.setScale(scale)
    holder.setH(heading)
    lo, hi = holder.getTightBounds()
    cx, cy = (lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5
    holder.setPos(-cx, -cy, -lo.z)
    return holder


# Teddy's racing-io sports cars, used as the yellow-car traffic.
# Source GLBs are Draco-compressed; these copies are decoded so Panda3D can load them.
# heading: rotation about Z that turns the model's nose to +Y.
HD_TRAFFIC_CARS = (
    {"name": "r8", "file": "r8.glb", "heading": 180.0, "label": "Audi R8"},
    {"name": "concept", "file": "concept.glb", "heading": 180.0, "label": "Legend GT"},
    {"name": "apex", "file": "apex.glb", "heading": 180.0, "label": "Apex GT"},
)
HD_CAR_LENGTH = 4.5  # metres, matches the yellow-car collision length
HD_CAR_WIDTH = 1.9   # metres, matches the yellow-car collision width
_HD_PROTO = {}


def _racing_io_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "models", "racing_io")


def hd_car_for_id(traffic_id):
    """Pick one of the three racing-io cars from a traffic id such as T1, T2, ..."""
    n = 0
    digits = "".join(ch for ch in str(traffic_id) if ch.isdigit())
    if digits:
        n = int(digits) - 1
    return HD_TRAFFIC_CARS[n % len(HD_TRAFFIC_CARS)]



def _fix_pbr_for_fixed_function(root):
    """Panda3D fixed-function lighting uses Material.diffuse, not PBR baseColor.

    panda3d-gltf stores the glTF base color in baseColor and binds metallic-
    roughness fallback textures, which makes these cars render flat white in
    the racing scene. Copy baseColor into diffuse/ambient and drop the fallback
    texture stages so the original paint shows.
    """
    for np in root.findAllMatches("**/+GeomNode"):
        gn = np.node()
        for i in range(gn.getNumGeoms()):
            state = gn.getGeomState(i)
            ma = state.getAttrib(MaterialAttrib.getClassType())
            if ma is None:
                continue
            mat = ma.getMaterial()
            if mat is None:
                continue
            mat = mat.__class__(mat)
            bc = mat.getBaseColor()
            mat.setDiffuse(bc)
            mat.setAmbient(type(bc)(bc[0] * 0.55, bc[1] * 0.55, bc[2] * 0.55, bc[3]))
            state = state.setAttrib(MaterialAttrib.make(mat))
            ta = state.getAttrib(TextureAttrib.getClassType())
            if ta is not None:
                new_ta = TextureAttrib.make()
                kept = False
                for si in range(ta.getNumOnStages()):
                    stage = ta.getOnStage(si)
                    tex = ta.getOnTexture(stage)
                    name = tex.getName() if tex else ""
                    if "fallback" in name:
                        continue
                    if si == 0 or stage.getMode() == stage.MModulate:
                        new_ta = new_ta.addOnStage(stage, tex)
                        kept = True
                if kept:
                    state = state.setAttrib(new_ta)
                else:
                    state = state.removeAttrib(TextureAttrib.getClassType())
            gn.setGeomState(i, state)
            # This scene ignores glTF material colors; node color is respected.
            np.setColor(bc[0], bc[1], bc[2], bc[3], 1)


def _hd_prototype(loader, spec):
    key = spec["name"]
    if key in _HD_PROTO:
        return _HD_PROTO[key]
    path = os.path.join(_racing_io_dir(), spec["file"])
    model = loader.loadModel(Filename.fromOsSpecific(path))
    root = NodePath("hd_" + key)
    holder = root.attachNewNode("fit")
    model.reparentTo(holder)
    holder.setH(spec["heading"])
    lo, hi = holder.getTightBounds()
    length = max(hi.y - lo.y, 0.001)
    width = max(hi.x - lo.x, 0.001)
    # Uniform scale that fits inside the yellow-car collision box (4.5 m x 1.9 m).
    holder.setScale(min(HD_CAR_LENGTH / length, HD_CAR_WIDTH / width))
    _fix_pbr_for_fixed_function(root)
    lo, hi = holder.getTightBounds()
    cx = (lo.x + hi.x) * 0.5
    cy = (lo.y + hi.y) * 0.5
    holder.setPos(-cx, -cy, -lo.z)
    _HD_PROTO[key] = root
    return root


def build_hd_traffic_car(loader, traffic_id):
    spec = hd_car_for_id(traffic_id)
    proto = _hd_prototype(loader, spec)
    root = NodePath("traffic_" + spec["name"])
    proto.copyTo(root)
    return root, []


def build_traffic_model(kind, loader, models_dir, build_car, traffic_id=None):
    """Return (root NodePath, wheels list) for a traffic type.

    build_car is Scene3D._build_car, reused for the box truck so
    it uses exactly the existing MetaDrive car assembly (body + 4 wheels).
    Yellow-car traffic uses Teddy's racing-io sports cars (R8, Legend GT, Apex GT).
    """
    yellow = Vec4(0.96, 0.80, 0.08, 1.0)
    if kind == "yellow_car":
        if traffic_id is None:
            traffic_id = "T1"
        try:
            return build_hd_traffic_car(loader, traffic_id)
        except Exception:
            return build_car("130", yellow, is_racer=False)[:2]
    if kind == "box_truck":
        root, wheels, _ = build_car("truck", Vec4(1.0, 1.0, 1.0, 1.0), is_racer=False)
        return root, wheels
    root = NodePath("traffic_" + kind)
    if kind == "bicycle":
        m = _load(loader, models_dir, os.path.join("bicycle", "scene.gltf"))
        _paint_bicycle(m)
        # Bicycle length runs along its own X axis with the front wheel at +X; turn it to face +Y.
        _fit(m, root, 0.112, heading=-90.0)
        return root, []
    if kind == "pedestrian":
        m = _load(loader, models_dir, os.path.join("pedestrian", "scene.gltf"))
        _fit(m, root, 0.0094, heading=PEDESTRIAN_HEADING)
        return root, []
    if kind == "pickup":
        build_pickup(root)
        return root, []
    if kind == "semi":
        build_semi(root)
        return root, []
    if kind == "motorcycle":
        build_motorcycle(root)
        return root, []
    raise ValueError("unknown traffic type %r" % (kind,))


PEDESTRIAN_HEADING = 180.0
