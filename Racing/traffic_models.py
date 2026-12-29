"""3D traffic & roadside scenery models for the AI racing harness.

Uses real HD CC0 .glb models (Teddy's racing-io sports cars + Grab3D/Quaternius
vehicles, arms-down pedestrians, trees, bushes, and buildings) scaled strictly
to real-world dimensions relative to a 3.5 m lane (14.0 m track width).

Model convention: forward is +Y, up is +Z, ground z=0.
"""
import math
import os
import random

from panda3d.core import (
    CardMaker,
    ColorAttrib,
    Filename,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    Material,
    MaterialAttrib,
    NodePath,
    PNMImage,
    RescaleNormalAttrib,
    Shader,
    ShaderAttrib,
    ShaderInput,
    Texture,
    TextureAttrib,
    TransparencyAttrib,
    Vec4,
)

TRAFFIC_TYPES = ("yellow_car", "box_truck", "semi", "pickup", "motorcycle", "bicycle", "pedestrian")

TRAFFIC_LABELS = {
    "yellow_car": "Sports car",
    "box_truck": "Box truck",
    "semi": "Semi truck",
    "pickup": "Pickup truck",
    "motorcycle": "Motorcycle",
    "bicycle": "Bicycle",
    "pedestrian": "Person",
}

# Collision footprint (metres) matching scaled visual meshes: (length_along_Y, width_across_X).
TRAFFIC_SIZE = {
    "yellow_car": (4.5, 1.9),
    "box_truck": (7.0, 2.4),
    "semi": (14.2, 2.5),
    "pickup": (5.3, 2.0),
    "motorcycle": (2.2, 0.85),
    "bicycle": (1.8, 0.65),
    "pedestrian": (0.5, 0.55),
}

# Diverse automotive paint palette for episode-level training color randomization.
RANDOM_PAINT_PALETTE = (
    (0.84, 0.14, 0.12),  # crimson red
    (0.12, 0.34, 0.82),  # cobalt blue
    (0.92, 0.74, 0.10),  # taxi yellow
    (0.14, 0.58, 0.26),  # forest green
    (0.92, 0.42, 0.08),  # vivid orange
    (0.90, 0.91, 0.93),  # pearl white
    (0.58, 0.62, 0.67),  # metallic silver
    (0.22, 0.24, 0.28),  # charcoal grey
    (0.10, 0.60, 0.64),  # deep teal
    (0.52, 0.18, 0.62),  # plum purple
    (0.56, 0.34, 0.18),  # bronze brown
    (0.76, 0.20, 0.46),  # magenta berry
)


# ---------------------------------------------------------------- mesh helpers
def _make_mat(name, rgba, glossy=False, shininess=None):
    mat = Material(name)
    r, g, b = rgba[0], rgba[1], rgba[2]
    a = rgba[3] if len(rgba) > 3 else 1.0
    mat.setDiffuse(Vec4(r, g, b, a))
    mat.setAmbient(Vec4(r * 0.26, g * 0.26, b * 0.26, a))
    if glossy:
        mat.setSpecular(Vec4(0.85, 0.85, 0.85, 1.0))
        mat.setShininess(76.0 if shininess is None else float(shininess))
    else:
        mat.setSpecular(Vec4(0.10, 0.10, 0.10, 1.0))
        mat.setShininess(12.0 if shininess is None else float(shininess))
    return mat


def _geom(name, verts, norms, tris, color, glossy=False):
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
    _apply_phong_node(np_, color, glossy=glossy)
    return np_


def make_box(name, sx, sy, sz, color, center=(0.0, 0.0, 0.0), glossy=False):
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
    return _geom(name, verts, norms, tris, color, glossy=glossy)


def make_cylinder(name, radius, length, color, axis="z", segs=16, center=(0.0, 0.0, 0.0), r2=None, glossy=False):
    r2 = radius if r2 is None else r2
    hl = length * 0.5
    cx, cy, cz = center
    verts, norms, tris = [], [], []

    def put(a, l, r):
        c, s = math.cos(a), math.sin(a)
        if axis == "x":
            return (l + cx, r * c + cy, r * s + cz), (0.0, c, s)
        if axis == "y":
            return (r * c + cx, l + cy, r * s + cz), (c, 0.0, s)
        return (r * c + cx, r * s + cy, l + cz), (c, s, 0.0)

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
    return _geom(name, verts, norms, tris, color, glossy=glossy)


# ---------------------------------------------------------------- contact shadows
_SHADOW_TEX = None


def _get_shadow_texture():
    global _SHADOW_TEX
    if _SHADOW_TEX is not None:
        return _SHADOW_TEX
    size = 64
    img = PNMImage(size, size, 4)
    half = (size - 1) * 0.5
    for y in range(size):
        dy = (y - half) / half
        for x in range(size):
            dx = (x - half) / half
            # Rounded-oval soft contact shadow falloff
            r = math.sqrt(dx * dx + dy * dy)
            if r >= 1.0:
                a = 0.0
            else:
                # Smooth cosine falloff: dark core under chassis, soft feather at edge
                core = max(0.0, min(1.0, (1.0 - r) / 0.55))
                a = 0.76 * (0.5 - 0.5 * math.cos(core * math.pi))
            img.setXelA(x, y, 0.02, 0.02, 0.03, a)
    tex = Texture("contact_shadow")
    tex.load(img)
    tex.setWrapU(Texture.WMClamp)
    tex.setWrapV(Texture.WMClamp)
    tex.setMinfilter(Texture.FTLinear)
    tex.setMagfilter(Texture.FTLinear)
    _SHADOW_TEX = tex
    return tex


def attach_contact_shadow(root, width, length, z=0.045):
    """Attach a soft grounded contact shadow quad under a vehicle or pedestrian."""
    hw = width * 0.62
    hl = length * 0.58
    cm = CardMaker("contact_shadow")
    cm.setFrame(-hw, hw, -hl, hl)
    sh = root.attachNewNode(cm.generate())
    sh.setP(-90.0)
    sh.setZ(z)
    sh.setTexture(_get_shadow_texture())
    sh.setTransparency(TransparencyAttrib.MAlpha)
    sh.setLightOff(1)
    sh.setShader(_get_shadow_shader(), 1)
    sh.setDepthWrite(False)
    sh.setTwoSided(True)
    sh.setColor(1.0, 1.0, 1.0, 1.0)
    sh.setBin("transparent", 20)
    return sh


# ---------------------------------------------------------------- PBR -> Blinn-Phong material fix
_GLASS_KEYS = ("windshield", "windscreen", "glass", "window")
_GLASS_EXCLUDE = ("gasket", "wiper", "frame", "trim", "lamp", "light", "mirror", "housing", "pillar")
_MATTE_KEYS = (
    "tire", "tyre", "rubber", "tread", "interior", "seat", "cloth", "fabric",
    "floormat", "dashboard", "carpet", "leather", "plastic", "grille", "grill",
    "vent", "brake", "caliper", "exhaust", "undercarriage", "chassis", "mudflap",
    "wicker", "chain", "pedal", "grip", "saddle",
)
_NO_TINT_KEYS = (
    "tire", "tyre", "rubber", "wheel", "rim", "hubcap", "glass", "window", "windshield",
    "lamp", "light", "headlight", "taillight", "brakelight", "chrome", "silver",
    "interior", "seat", "grille", "grill", "bumper", "exhaust", "mirror", "plate",
    "frame", "chain", "brake", "disc", "caliper", "wicker", "black", "charcoal",
    "dark", "trim", "gasket", "wiper",
)



# ---------------------------------------------------------------- GLSL 120 Blinn-Phong automotive shader
_PHONG_SHADER = None

_PHONG_VERT = """#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ModelMatrix;
uniform mat3 p3d_NormalMatrix;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec2 p3d_MultiTexCoord0;
out vec3 v_norm_view;
out vec3 v_norm_world;
out vec3 v_pos_view;
out vec2 v_uv;
void main() {
    vec4 mv = p3d_ModelViewMatrix * p3d_Vertex;
    v_pos_view = mv.xyz;
    v_norm_view = normalize(p3d_NormalMatrix * p3d_Normal);
    v_norm_world = normalize(mat3(p3d_ModelMatrix) * p3d_Normal);
    v_uv = p3d_MultiTexCoord0;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

_PHONG_FRAG = """#version 150
uniform mat4 p3d_ViewMatrix;
uniform sampler2D p3d_Texture0;
uniform vec4 u_diffuse;
uniform vec4 u_params; // x=has_tex, y=spec_str, z=shininess, w=fresnel_str
in vec3 v_norm_view;
in vec3 v_norm_world;
in vec3 v_pos_view;
in vec2 v_uv;
out vec4 fragColor;
void main() {
    vec3 N = normalize(v_norm_view);
    vec3 Nw = normalize(v_norm_world);
    vec3 V = normalize(-v_pos_view);
    vec3 sun_w = normalize(vec3(0.55, -0.42, 0.72));
    vec3 fill_w = normalize(vec3(-0.60, 0.45, 0.40));
    vec3 L = normalize(mat3(p3d_ViewMatrix) * sun_w);
    vec3 L2 = normalize(mat3(p3d_ViewMatrix) * fill_w);

    float ndl = max(dot(N, L), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), u_params.z) * u_params.y;
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0) * u_params.w;

    float hemi = clamp(0.5 + 0.5 * Nw.z, 0.0, 1.0);
    vec3 amb = mix(vec3(0.16, 0.17, 0.20), vec3(0.34, 0.38, 0.46), hemi);

    vec3 base = u_diffuse.rgb;
    if (u_params.x > 0.5) {
        base *= texture(p3d_Texture0, v_uv).rgb;
    }

    vec3 sky_refl = vec3(0.68, 0.80, 0.96) * fresnel;
    vec3 lit = base * (amb + vec3(0.96, 0.92, 0.84) * ndl + vec3(0.22, 0.27, 0.36) * ndl2)
             + vec3(1.0, 0.98, 0.94) * spec
             + sky_refl;
    fragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
"""

_SHADOW_SHADER = None
_SHADOW_VERT = """#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 v_uv;
void main() {
    v_uv = p3d_MultiTexCoord0;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""
_SHADOW_FRAG = """#version 150
uniform sampler2D p3d_Texture0;
in vec2 v_uv;
out vec4 fragColor;
void main() {
    vec4 s = texture(p3d_Texture0, v_uv);
    fragColor = s;
}
"""
def _get_shadow_shader():
    global _SHADOW_SHADER
    if _SHADOW_SHADER is None:
        _SHADOW_SHADER = Shader.make(Shader.SL_GLSL, _SHADOW_VERT, _SHADOW_FRAG)
    return _SHADOW_SHADER


def _get_phong_shader():
    global _PHONG_SHADER
    if _PHONG_SHADER is None:
        _PHONG_SHADER = Shader.make(Shader.SL_GLSL, _PHONG_VERT, _PHONG_FRAG)
    return _PHONG_SHADER


def _apply_phong_node(np_, color, glossy=False):
    sh = _get_phong_shader()
    r, g, b = float(color[0]), float(color[1]), float(color[2])
    spec_str = 0.72 if glossy else 0.08
    shininess = 72.0 if glossy else 12.0
    fresnel = 0.18 if glossy else 0.02
    np_.setShader(sh, 1)
    np_.setShaderInput("u_diffuse", Vec4(r, g, b, 1.0))
    np_.setShaderInput("u_params", Vec4(0.0, spec_str, shininess, fresnel))


def _fix_pbr_for_fixed_function(root, glossy=True, tint_rgb=None, use_shader=True):
    """Apply per-pixel GLSL Blinn-Phong automotive shading to glTF models.

    Works identically on macOS OpenGL 2.1 and Linux MSI EGL OpenGL:
    - Real 3D shading gradients across curved body panels (sun + fill + hemisphere).
    - Glossy automotive clearcoat specular + subtle sky Fresnel on painted panels.
    - Dark tinted glossy glass on windshields/windows (never solid white).
    - Matte finish on tires, rubber, interiors, pedestrians, and scenery.
    - Optional tint_rgb for episode-level traffic color randomization.
    """
    sh = _get_phong_shader() if use_shader else None
    root.clearColor()
    root.setAttrib(RescaleNormalAttrib.make(RescaleNormalAttrib.MNormalize), 1)

    for np in root.findAllMatches("**/+GeomNode"):
        np.clearColor()
        gn = np.node()
        nname = np.getName()
        for i in range(gn.getNumGeoms()):
            state = gn.getGeomState(i)
            ma = state.getAttrib(MaterialAttrib.getClassType())
            mat_orig = ma.getMaterial() if ma is not None else None
            mname = mat_orig.getName() if mat_orig is not None else ""
            low = (mname + " " + nname).lower()

            if mat_orig is not None:
                bc = mat_orig.getBaseColor()
                r, g, b, a = float(bc[0]), float(bc[1]), float(bc[2]), float(bc[3])
            else:
                r, g, b, a = 0.75, 0.75, 0.75, 1.0

            is_glass = (
                (any(k in low for k in _GLASS_KEYS) and not any(k in low for k in _GLASS_EXCLUDE))
                or (glossy and a < 0.82 and not any(k in low for k in ("light", "lamp", "tail", "brake")))
            )
            is_matte = (not glossy) or any(k in low for k in _MATTE_KEYS)

            # Clean texture stages: keep only genuine albedo stage 0
            ta = state.getAttrib(TextureAttrib.getClassType())
            kept_albedo_tex = False
            if is_glass:
                state = state.removeAttrib(TextureAttrib.getClassType())
            elif ta is not None:
                new_ta = TextureAttrib.make()
                for si in range(ta.getNumOnStages()):
                    stage = ta.getOnStage(si)
                    tex = ta.getOnTexture(stage)
                    tname = (tex.getName() if tex else "").lower()
                    if "fallback" in tname:
                        continue
                    if si == 0:
                        new_ta = new_ta.addOnStage(stage, tex)
                        kept_albedo_tex = True
                        break
                if kept_albedo_tex:
                    state = state.setAttrib(new_ta)
                else:
                    state = state.removeAttrib(TextureAttrib.getClassType())

            if is_glass:
                dr, dg, db = 0.05, 0.08, 0.13
                spec_str, shininess, fresnel = 0.95, 110.0, 0.35
                state = state.setAttrib(TransparencyAttrib.make(TransparencyAttrib.MNone))
            elif is_matte:
                dr, dg, db = r, g, b
                spec_str, shininess, fresnel = 0.08, 12.0, 0.02
            else:
                dr, dg, db = r, g, b
                if tint_rgb is not None and not any(k in low for k in _NO_TINT_KEYS):
                    tr, tg, tb = tint_rgb
                    if kept_albedo_tex:
                        dr, dg, db = 0.30 + 0.70 * tr, 0.30 + 0.70 * tg, 0.30 + 0.70 * tb
                    else:
                        dr, dg, db = tr, tg, tb
                spec_str, shininess, fresnel = 0.78, 76.0, 0.22

            if sh is not None:
                sa = ShaderAttrib.make(sh)
                sa = sa.setShaderInput(ShaderInput("u_diffuse", Vec4(dr, dg, db, 1.0)))
                sa = sa.setShaderInput(ShaderInput("u_params", Vec4(1.0 if kept_albedo_tex else 0.0, spec_str, shininess, fresnel)))
                state = state.setAttrib(sa)
            else:
                # Fallback for CPU-skinned Actor meshes
                mat = Material(mname or ("mat_%d" % i))
                mat.setDiffuse(Vec4(dr, dg, db, 1.0))
                mat.setAmbient(Vec4(dr * 0.35, dg * 0.35, db * 0.35, 1.0))
                mat.setSpecular(Vec4(0.08, 0.08, 0.08, 1.0))
                mat.setShininess(10.0)
                state = state.setAttrib(MaterialAttrib.make(mat))
                if not kept_albedo_tex:
                    state = state.setAttrib(ColorAttrib.makeFlat(Vec4(dr, dg, db, 1.0)))

            gn.setGeomState(i, state)


# ---------------------------------------------------------------- seated riders (for bike-only GLBs)
def _add_seated_rider(root, kind="motorcycle"):
    """Add a realistic seated rider with helmet so motorcycle/bicycle aren't riderless."""
    rider = root.attachNewNode("seated_rider")
    if kind == "motorcycle":
        jacket = (0.14, 0.16, 0.20, 1.0)
        pants = (0.16, 0.20, 0.30, 1.0)
        helmet = (0.86, 0.16, 0.14, 1.0)
        visor = (0.04, 0.06, 0.10, 1.0)
        # Torso leaning slightly forward toward handlebars (+Y)
        torso = make_box("r_torso", 0.36, 0.24, 0.50, jacket, center=(0.0, -0.10, 1.02))
        torso.setP(-18.0)
        torso.reparentTo(rider)
        # Helmeted head
        head = make_cylinder("r_head", 0.13, 0.24, helmet, axis="z", segs=14, center=(0.0, 0.02, 1.38), glossy=True)
        head.reparentTo(rider)
        vis = make_box("r_visor", 0.22, 0.10, 0.09, visor, center=(0.0, 0.11, 1.39), glossy=True)
        vis.reparentTo(rider)
        # Arms reaching forward to handlebars
        for sx in (-0.21, 0.21):
            arm = make_cylinder("r_arm", 0.055, 0.46, jacket, axis="y", segs=10, center=(sx, 0.16, 1.06))
            arm.setP(-14.0)
            arm.reparentTo(rider)
        # Legs astride seat
        for sx in (-0.17, 0.17):
            thigh = make_cylinder("r_thigh", 0.075, 0.38, pants, axis="y", segs=10, center=(sx, -0.04, 0.72))
            thigh.setP(-22.0)
            thigh.reparentTo(rider)
            shin = make_cylinder("r_shin", 0.06, 0.40, (0.10, 0.10, 0.12, 1.0), axis="z", segs=10, center=(sx, 0.06, 0.46))
            shin.reparentTo(rider)
    else:
        shirt = (0.16, 0.52, 0.78, 1.0)
        shorts = (0.18, 0.20, 0.24, 1.0)
        skin = (0.86, 0.68, 0.54, 1.0)
        helmet = (0.94, 0.78, 0.12, 1.0)
        torso = make_box("c_torso", 0.32, 0.22, 0.48, shirt, center=(0.0, -0.14, 1.18))
        torso.setP(-16.0)
        torso.reparentTo(rider)
        head = make_cylinder("c_head", 0.105, 0.20, skin, axis="z", segs=12, center=(0.0, -0.02, 1.50))
        head.reparentTo(rider)
        helm = make_cylinder("c_helm", 0.12, 0.11, helmet, axis="z", segs=12, center=(0.0, -0.02, 1.58), glossy=True)
        helm.reparentTo(rider)
        for sx in (-0.18, 0.18):
            arm = make_cylinder("c_arm", 0.045, 0.44, skin, axis="y", segs=8, center=(sx, 0.10, 1.16))
            arm.setP(-22.0)
            arm.reparentTo(rider)
            leg = make_cylinder("c_leg", 0.055, 0.54, shorts, axis="z", segs=8, center=(sx * 0.72, -0.12, 0.68))
            leg.reparentTo(rider)
    return rider


# ---------------------------------------------------------------- asset loading & scaling
def _assets_dir(sub):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "models", sub)


HD_TRAFFIC_CARS = (
    {"name": "r8", "file": "r8.glb", "heading": 180.0, "label": "Audi R8"},
    {"name": "concept", "file": "concept.glb", "heading": 180.0, "label": "Legend GT"},
    {"name": "apex", "file": "apex.glb", "heading": 180.0, "label": "Apex GT"},
)

# Real-world target (length_Y, width_X, max_height_Z, heading_deg) for HD traffic pack
HD_PACK_VEHICLES = {
    "box_truck":  {"file": "box_truck.glb",    "L": 7.0,  "W": 2.4,  "H": 3.3,  "heading": 180.0, "glossy": True},
    "semi":       {"file": "semi_truck.glb",   "L": 14.2, "W": 2.5,  "H": 4.0,  "heading": 180.0, "glossy": True},
    "pickup":     {"file": "pickup_truck.glb", "L": 5.3,  "W": 2.0,  "H": 1.85, "heading": 180.0, "glossy": True},
    "motorcycle": {"file": "motorcycle.glb",   "L": 2.2,  "W": 0.85, "H": 1.25, "heading": 180.0, "glossy": True, "rider": True},
    "bicycle":    {"file": "bicycle.glb",      "L": 1.8,  "W": 0.65, "H": 1.10, "heading": 180.0, "glossy": True, "rider": True},
}

_PROTO_CACHE = {}
_SCENERY_PROTO = {}


def hd_car_for_id(traffic_id):
    n = 0
    digits = "".join(ch for ch in str(traffic_id or "1") if ch.isdigit())
    if digits:
        n = int(digits) - 1
    return HD_TRAFFIC_CARS[n % len(HD_TRAFFIC_CARS)]


def _fit_to_dimensions(model, root, target_L, target_W, target_H=None, heading=0.0):
    """Scale model proportionally to real-world (L along +Y, W along X, optional H along Z) and ground at z=0."""
    holder = root.attachNewNode("fit")
    model.reparentTo(holder)
    holder.setH(heading)
    lo, hi = holder.getTightBounds()
    dx = max(1e-4, hi.x - lo.x)
    dy = max(1e-4, hi.y - lo.y)
    dz = max(1e-4, hi.z - lo.z)
    # Match exact length & width footprint while keeping realistic height
    sx = target_W / dx
    sy = target_L / dy
    if target_H is not None:
        sz = target_H / dz
    else:
        sz = (sx + sy) * 0.5
    holder.setScale(sx, sy, sz)
    lo2, hi2 = holder.getTightBounds()
    cx = (lo2.x + hi2.x) * 0.5
    cy = (lo2.y + hi2.y) * 0.5
    holder.setPos(-cx, -cy, -lo2.z)
    return holder


def _load_vehicle_proto(loader, cache_key, filepath, target_L, target_W, target_H, heading, glossy=True, tint_rgb=None, rider_kind=None):
    key = (cache_key, tint_rgb)
    if key in _PROTO_CACHE:
        return _PROTO_CACHE[key]
    m = loader.loadModel(Filename.fromOsSpecific(filepath))
    _fix_pbr_for_fixed_function(m, glossy=glossy, tint_rgb=tint_rgb)
    proto = NodePath("proto_" + cache_key)
    _fit_to_dimensions(m, proto, target_L, target_W, target_H, heading=heading)
    if rider_kind:
        _add_seated_rider(proto, kind=rider_kind)
    attach_contact_shadow(proto, target_W, target_L)
    _PROTO_CACHE[key] = proto
    return proto


def _build_pedestrian(traffic_id, color_tint=None):
    """Build an arms-down standing pedestrian using Actor posed in Idle frame 0 (NO T-pose)."""
    from direct.actor.Actor import Actor

    n = 0
    digits = "".join(ch for ch in str(traffic_id or "1") if ch.isdigit())
    if digits:
        n = int(digits)
    fname = "pedestrian_woman.glb" if (n % 2 == 0) else "pedestrian_man.glb"
    fpath = os.path.join(_assets_dir("hd_pack"), fname)

    root = NodePath("traffic_pedestrian")
    actor = Actor(Filename.fromOsSpecific(fpath))
    anims = actor.getAnimNames()
    if "Idle" in anims:
        actor.pose("Idle", 0)
    elif anims:
        actor.pose(anims[0], 0)
    actor.update()

    _fix_pbr_for_fixed_function(actor, glossy=False, tint_rgb=None, use_shader=True)

    # Scale uniformly to real human height (1.75 m) — Idle pose has arms down (~0.50 m wide)
    holder = root.attachNewNode("fit")
    actor.reparentTo(holder)
    holder.setH(PEDESTRIAN_HEADING)
    tb = holder.getTightBounds()
    if tb is not None:
        lo, hi = tb
        dz = max(1e-4, hi.z - lo.z)
    else:
        dz = 1.67 if "woman" in fname else 1.79
    scale = 1.75 / dz
    holder.setScale(scale)
    tb2 = holder.getTightBounds()
    if tb2 is not None:
        lo2, hi2 = tb2
        cx = (lo2.x + hi2.x) * 0.5
        cy = (lo2.y + hi2.y) * 0.5
        holder.setPos(-cx, -cy, -lo2.z)
    else:
        holder.setPos(0.0, 0.0, 0.0)
    # Keep Actor reference alive on root so the posed skeleton is never GC'd
    root.setPythonTag("actor", actor)
    attach_contact_shadow(root, 0.70, 0.65)
    return root, []


def pick_random_paint(rng=None):
    r = rng if rng is not None else random
    return r.choice(RANDOM_PAINT_PALETTE)


def build_traffic_model(kind, loader, models_dir, build_car, traffic_id=None, color_tint=None):
    """Return (root NodePath, wheels list) for a traffic type."""
    if kind == "yellow_car":
        spec = hd_car_for_id(traffic_id or "T1")
        fpath = os.path.join(_assets_dir("racing_io"), spec["file"])
        proto = _load_vehicle_proto(
            loader,
            "car_" + spec["name"],
            fpath,
            target_L=4.5,
            target_W=1.9,
            target_H=1.35,
            heading=spec["heading"],
            glossy=True,
            tint_rgb=color_tint,
        )
        root = NodePath("traffic_" + spec["name"])
        proto.copyTo(root)
        return root, []

    if kind == "pedestrian":
        return _build_pedestrian(traffic_id, color_tint=color_tint)

    if kind in HD_PACK_VEHICLES:
        spec = HD_PACK_VEHICLES[kind]
        fpath = os.path.join(_assets_dir("hd_pack"), spec["file"])
        proto = _load_vehicle_proto(
            loader,
            "hd_" + kind,
            fpath,
            target_L=spec["L"],
            target_W=spec["W"],
            target_H=spec["H"],
            heading=spec["heading"],
            glossy=spec["glossy"],
            tint_rgb=color_tint,
            rider_kind=kind if spec.get("rider") else None,
        )
        root = NodePath("traffic_" + kind)
        proto.copyTo(root)
        return root, []

    raise ValueError("unknown traffic type %r" % (kind,))


# ---------------------------------------------------------------- roadside scenery
SCENERY_FILES = {
    "pine_tree": "pine_tree.glb",
    "spruce_tree": "spruce_tree.glb",
    "birch_tree": "birch_tree.glb",
    "oak_tree": "oak_tree.glb",
    "bush": "bush.glb",
    "berry_bush": "berry_bush.glb",
    "apartment_building": "apartment_building.glb",
    "office_building": "office_building.glb",
    "harbor_warehouse": "harbor_warehouse.glb",
    "factory": "factory.glb",
}


def build_scenery_model(loader, kind, target_height):
    """Return a NodePath for a roadside tree, bush, or building scaled to target_height (metres)."""
    fname = SCENERY_FILES[kind]
    if kind not in _SCENERY_PROTO:
        fpath = os.path.join(_assets_dir("hd_pack"), fname)
        m = loader.loadModel(Filename.fromOsSpecific(fpath))
        _fix_pbr_for_fixed_function(m, glossy=False)
        proto = NodePath("scenery_proto_" + kind)
        holder = proto.attachNewNode("fit")
        m.reparentTo(holder)
        lo, hi = holder.getTightBounds()
        dz = max(1e-4, hi.z - lo.z)
        # Normalize prototype to unit height (1.0 m) grounded at z=0, centered x/y
        s = 1.0 / dz
        holder.setScale(s)
        lo2, hi2 = holder.getTightBounds()
        cx = (lo2.x + hi2.x) * 0.5
        cy = (lo2.y + hi2.y) * 0.5
        holder.setPos(-cx, -cy, -lo2.z)
        _SCENERY_PROTO[kind] = proto

    root = NodePath("scenery_" + kind)
    inst = _SCENERY_PROTO[kind].copyTo(root)
    inst.setScale(float(target_height))
    return root


PEDESTRIAN_HEADING = 0.0
