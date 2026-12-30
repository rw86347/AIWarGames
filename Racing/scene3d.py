"""Panda3D + MetaDrive 3D renderer for the AI racing harness - FROZEN (part of the GUI).

Uses MetaDrive's real 3D vehicle models (ferra, 130, beetle) and textures inside
Panda3D offscreen buffers to render:
  - Elevated 3D bird's-eye camera of the whole closed circuit
  - Driver A (red Ferrari) and Driver B (blue Ferrari) 3D windshield cameras
  - 4 surround cameras (front, left, right, rear) per driver for UDP delivery
  - Real 3D animated explosions (fireball, shockwave ring, sparks, smoke)
"""
import math
import os
import numpy as np

from panda3d.core import (
    AmbientLight,
    CardMaker,
    DirectionalLight,
    PerspectiveLens,
    Spotlight,
    Filename,
    Fog,
    FrameBufferProperties,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    GraphicsOutput,
    GraphicsPipe,
    Material,
    NodePath,
    Texture,
    TransparencyAttrib,
    Vec3,
    Vec4,
    WindowProperties,
    loadPrcFileData,
)

import metadrive

from traffic_models import _fix_pbr_for_fixed_function, attach_contact_shadow, build_scenery_model, build_traffic_model, pick_random_paint


def _make_quad_strip(name, quads, color=None, with_uv=False, two_sided=False):
    """Build a GeomNode from a list of quads.
    Each quad is ((x0,y0,z0),(x1,y1,z1),(x2,y2,z2),(x3,y3,z3)) or with UVs and/or RGBA.
    """
    if with_uv:
        fmt = GeomVertexFormat.getV3n3t2()
    elif color is None:
        fmt = GeomVertexFormat.getV3n3c4()
    else:
        fmt = GeomVertexFormat.getV3n3()
    vdata = GeomVertexData(name, fmt, Geom.UHStatic)
    vdata.setNumRows(len(quads) * 4)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord") if with_uv else None
    cw = GeomVertexWriter(vdata, "color") if (color is None and not with_uv) else None
    tris = GeomTriangles(Geom.UHStatic)
    idx = 0
    for q in quads:
        if with_uv:
            p0, p1, p2, p3, u0, u1, u2, u3 = q
            col = None
        elif color is None:
            p0, p1, p2, p3, col = q
        else:
            p0, p1, p2, p3 = q
            col = None
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        pts = (p0, p1, p2, p3)
        uvs = (u0, u1, u2, u3) if with_uv else None
        for k in range(4):
            vw.addData3f(*pts[k])
            nw.addData3f(nx, ny, nz)
            if tw is not None:
                tw.addData2f(*uvs[k])
            if cw is not None:
                cw.addData4f(*col)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_node = NodePath(node)
    if color is not None:
        np_node.setColor(*color)
    if two_sided:
        np_node.setTwoSided(True)
    return np_node


def _make_box(name, sx, sy, sz, color):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    quads = [
        ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)),
        ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)),
        ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)),
        ((hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)),
        ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)),
        ((-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)),
    ]
    return _make_quad_strip(name, quads, color=color)


def _make_ring(name, r_in, r_out, segs=32):
    quads = []
    for i in range(segs):
        a0 = 2.0 * math.pi * i / segs
        a1 = 2.0 * math.pi * (i + 1) / segs
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        quads.append((
            (c0 * r_in, s0 * r_in, 0.0),
            (c0 * r_out, s0 * r_out, 0.0),
            (c1 * r_out, s1 * r_out, 0.0),
            (c1 * r_in, s1 * r_in, 0.0),
        ))
    return _make_quad_strip(name, quads, color=(1.0, 0.85, 0.35, 1.0), two_sided=True)



LIGHTING_PRESETS = {
    "day": {
        "sky": (0.46, 0.72, 0.96, 1.0),
        "ambient": (0.28, 0.30, 0.34, 1.0),
        "sun": (1.18, 1.12, 0.98, 1.0),
        "sun_hpr": (42.0, -48.0, 0.0),
        "fill": (0.26, 0.33, 0.46, 1.0),
        "fill_hpr": (-138.0, -24.0, 0.0),
        "fog_color": (0.55, 0.76, 0.96),
        "fog_range": (260.0, 720.0),
        "road_scale": (0.72, 0.72, 0.75, 1.0),
        "ground_scale": (0.85, 0.95, 0.82, 1.0),
        "lights_on": False,
    },
    "bright_day": {
        "sky": (0.58, 0.81, 0.99, 1.0),
        "ambient": (0.50, 0.52, 0.56, 1.0),
        "sun": (1.42, 1.38, 1.28, 1.0),
        "sun_hpr": (36.0, -58.0, 0.0),
        "fill": (0.40, 0.46, 0.56, 1.0),
        "fill_hpr": (-140.0, -30.0, 0.0),
        "fog_color": (0.66, 0.84, 0.99),
        "fog_range": (300.0, 820.0),
        "road_scale": (1.06, 1.06, 1.10, 1.0),
        "ground_scale": (0.98, 1.06, 0.94, 1.0),
        "lights_on": False,
    },
    "sunrise": {
        "sky": (0.43, 0.64, 0.87, 1.0),
        "ambient": (0.50, 0.54, 0.63, 1.0),
        "sun": (1.05, 0.88, 0.68, 1.0),
        # Sun sits low in the sky, visible above the horizon on the main straight.
        "sun_hpr": (106.0, -12.0, 0.0),
        "fill": (0.20, 0.23, 0.30, 1.0),
        "fill_hpr": (-74.0, -30.0, 0.0),
        "fog_color": (0.80, 0.77, 0.73),
        "fog_range": (150.0, 1100.0),
        "road_scale": (0.80, 0.81, 0.84, 1.0),
        "ground_scale": (0.84, 1.00, 0.82, 1.0),
        "lights_on": False,
    },
    "cloudy": {
        "sky": (0.62, 0.66, 0.70, 1.0),
        "ambient": (0.58, 0.60, 0.63, 1.0),
        "sun": (0.32, 0.34, 0.36, 1.0),
        "sun_hpr": (20.0, -72.0, 0.0),
        "fill": (0.22, 0.24, 0.27, 1.0),
        "fill_hpr": (-160.0, -35.0, 0.0),
        "fog_color": (0.64, 0.68, 0.72),
        "fog_range": (180.0, 560.0),
        "road_scale": (0.78, 0.79, 0.81, 1.0),
        "ground_scale": (0.74, 0.80, 0.72, 1.0),
        "lights_on": False,
    },
    "night": {
        "sky": (0.03, 0.04, 0.09, 1.0),
        "ambient": (0.15, 0.17, 0.26, 1.0),
        "sun": (0.24, 0.28, 0.40, 1.0),
        "sun_hpr": (42.0, -52.0, 0.0),
        "fill": (0.09, 0.11, 0.18, 1.0),
        "fill_hpr": (-138.0, -24.0, 0.0),
        "fog_color": (0.03, 0.04, 0.09),
        "fog_range": (340.0, 920.0),
        "road_scale": (0.72, 0.75, 0.82, 1.0),
        "ground_scale": (0.50, 0.58, 0.56, 1.0),
        "lights_on": True,
    },
}

# (length_Y, width_X, headlight_z, taillight_z, single_lamp, beam_len)
_VEHICLE_LIGHT_SPEC = {
    "racer":      (4.45, 1.88, 0.56, 0.68, False, 26.0),
    "yellow_car": (4.45, 1.88, 0.58, 0.70, False, 15.0),
    "pickup":     (5.25, 1.98, 0.82, 0.88, False, 16.0),
    "box_truck":  (6.95, 2.36, 0.92, 1.05, False, 16.0),
    "semi":       (14.1, 2.46, 1.02, 1.08, False, 18.0),
    "motorcycle": (2.15, 0.75, 0.82, 0.78, True,  12.0),
    "bicycle":    (1.75, 0.55, 0.78, 0.74, True,   7.0),
}


def _make_colored_quad_strip(name, quads, two_sided=False):
    """Build a GeomNode with per-vertex RGBA colors: each quad is ((p0,c0),(p1,c1),(p2,c2),(p3,c3))."""
    fmt = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData(name, fmt, Geom.UHStatic)
    vdata.setNumRows(len(quads) * 4)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)
    idx = 0
    for (p0, c0), (p1, c1), (p2, c2), (p3, c3) in quads:
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        for p, c in ((p0, c0), (p1, c1), (p2, c2), (p3, c3)):
            vw.addData3f(*p)
            nw.addData3f(nx, ny, nz)
            cw.addData4f(*c)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_node = NodePath(node)
    if two_sided:
        np_node.setTwoSided(True)
    return np_node


def _box_quads_world(cx, cy, cz, sx, sy, sz, color, yaw_rad=0.0):
    """Return 6 world-space quads (p0,p1,p2,p3,color) for an oriented box."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    def xf(lx, ly, lz):
        return (cx + lx * c - ly * s, cy + lx * s + ly * c, cz + lz)
    faces = [
        ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)),
        ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)),
        ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)),
        ((hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)),
        ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)),
        ((-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)),
    ]
    return [(xf(*a), xf(*b), xf(*c_), xf(*d), color) for (a, b, c_, d) in faces]


class Scene3D:
    """Offscreen Panda3D scene using MetaDrive's real 3D car models and textures."""

    def __init__(self, track, traffic_plan, bird_size=(1120, 400), wind_size=(540, 240), udp_size=(160, 120), randomize_traffic_colors=False, lighting_mode="day"):
        loadPrcFileData("", "window-type offscreen")
        loadPrcFileData("", "audio-library-name null")
        loadPrcFileData("", "notify-level error")
        loadPrcFileData("", "framebuffer-multisample 0")
        from direct.showbase.ShowBase import ShowBase

        self.base = ShowBase(windowType="offscreen")
        self.render = self.base.render
        self.loader = self.base.loader
        self.track = track
        self.randomize_traffic_colors = bool(randomize_traffic_colors)
        self.lighting_mode = "day"
        self._camera_buffers = []
        self._ego_spotlights = []
        self.racer_light_nodes = {}
        self.traffic_light_nodes = {}
        self.assets_dir = os.path.join(os.path.dirname(metadrive.__file__), "assets")
        self.models_dir = os.path.join(self.assets_dir, "models")
        self.tex_dir = os.path.join(self.assets_dir, "textures")

        self._setup_lighting()
        self._build_environment()
        self._build_track()
        self._build_streetlights()

        self.sphere_proto = self._load_model("sphere.egg")
        self.ring_proto = _make_ring("shockwave_proto", 0.72, 1.0, segs=36)

        # Build racers (A = Red Ferrari, B = Blue Ferrari)
        self.racer_nodes = {}
        self.racer_wheels = {}
        self.racer_paint_nodes = {}
        self.racer_base_color = {
            "A": Vec4(0.92, 0.08, 0.08, 1.0),
            "B": Vec4(0.08, 0.36, 0.96, 1.0),
        }
        for slot in ("A", "B"):
            root, wheels, paint_nodes = self._build_car("ferra", self.racer_base_color[slot], is_racer=True)
            bc = self.racer_base_color[slot]
            _fix_pbr_for_fixed_function(root, glossy=True, tint_rgb=(bc.x, bc.y, bc.z))
            attach_contact_shadow(root, 1.9, 4.5)
            root.reparentTo(self.render)
            self.racer_nodes[slot] = root
            self.racer_wheels[slot] = wheels
            self.racer_paint_nodes[slot] = paint_nodes
            self.racer_light_nodes[slot] = self._attach_vehicle_lights(root, "racer")
            slight = Spotlight("headlight_" + slot)
            slight.setColor(Vec4(2.1, 2.02, 1.82, 1.0))
            slight.setAttenuation(Vec3(1.0, 0.012, 0.0005))
            slight.setExponent(10.0)
            slens = PerspectiveLens()
            slens.setFov(58.0)
            slens.setNearFar(0.5, 85.0)
            slight.setLens(slens)
            slight_np = root.attachNewNode(slight)
            slight_np.setPos(0.0, 2.25, 0.80)
            slight_np.setHpr(0.0, -5.5, 0.0)
            self._ego_spotlights.append(slight_np)

        # Build predetermined traffic: yellow cars plus the mixed traffic types
        self.traffic_nodes = {}
        self.traffic_wheels = {}
        self.traffic_light_nodes = {}
        self.set_traffic_plan(traffic_plan)

        # Active 3D explosion visuals keyed by explosion id
        self.exp_visuals = {}

        # Cameras
        self.bird_buf, self.bird_tex, self.bird_cam = self._make_camera("bird", bird_size[0], bird_size[1], fov=52.0, near=2.0, far=1050.0)
        self.bird_cam.setPos(0.0, -260.0, 355.0)
        self.bird_cam.lookAt(0.0, -4.0, 0.0)

        self.wind_cams = {}
        self.udp_cams = {}
        for slot in ("A", "B"):
            buf, tex, cam = self._make_camera("wind_" + slot, wind_size[0], wind_size[1], fov=70.0, near=0.3, far=450.0)
            self.wind_cams[slot] = (buf, tex, cam)
            self.udp_cams[slot] = {}
            for cid in ("front", "left", "right", "rear"):
                ub, ut, uc = self._make_camera("udp_%s_%s" % (slot, cid), udp_size[0], udp_size[1], fov=78.0, near=0.3, far=350.0)
                self.udp_cams[slot][cid] = (ub, ut, uc)

        self._rendered_once = False
        self.set_lighting(lighting_mode)

    def set_traffic_plan(self, traffic_plan, randomize_colors=None, color_rng=None):
        """(Re)build the 3D traffic vehicles for a traffic plan (before the race starts)."""
        use_rand = self.randomize_traffic_colors if randomize_colors is None else bool(randomize_colors)
        for node in self.traffic_nodes.values():
            node.removeNode()
        self.traffic_nodes = {}
        self.traffic_wheels = {}
        for p in traffic_plan:
            kind = p.get("kind", "yellow_car")
            tint = p.get("color_tint")
            if tint is None and use_rand and kind != "pedestrian":
                tint = pick_random_paint(color_rng)
            root, wheels = build_traffic_model(
                kind, self.loader, self.models_dir, self._build_car,
                traffic_id=p.get("id"), color_tint=tint,
            )
            root.reparentTo(self.render)
            self.traffic_nodes[p["id"]] = root
            self.traffic_wheels[p["id"]] = wheels
            lnode = self._attach_vehicle_lights(root, kind)
            if lnode is not None:
                if not LIGHTING_PRESETS.get(self.lighting_mode, LIGHTING_PRESETS["day"])["lights_on"]:
                    lnode.hide()
                self.traffic_light_nodes[p["id"]] = lnode

    def _load_model(self, rel_path):
        p = os.path.join(self.models_dir, rel_path)
        return self.loader.loadModel(Filename.fromOsSpecific(p))

    def _load_texture(self, rel_path):
        p = os.path.join(self.tex_dir, rel_path)
        if not os.path.exists(p):
            return None
        tex = self.loader.loadTexture(Filename.fromOsSpecific(p))
        tex.setWrapU(Texture.WMRepeat)
        tex.setWrapV(Texture.WMRepeat)
        tex.setMinfilter(Texture.FTLinearMipmapLinear)
        tex.setMagfilter(Texture.FTLinear)
        return tex

    def _setup_lighting(self):
        self.base.setBackgroundColor(0.46, 0.72, 0.96, 1.0)
        self.amb_light = AmbientLight("ambient")
        self.amb_light.setColor(Vec4(0.28, 0.30, 0.34, 1.0))
        self.amb_np = self.render.attachNewNode(self.amb_light)
        self.render.setLight(self.amb_np)

        self.sun_light = DirectionalLight("sun")
        self.sun_light.setColor(Vec4(1.18, 1.12, 0.98, 1.0))
        self.sun_np = self.render.attachNewNode(self.sun_light)
        self.sun_np.setHpr(42.0, -48.0, 0.0)
        self.render.setLight(self.sun_np)

        self.fill_light = DirectionalLight("fill")
        self.fill_light.setColor(Vec4(0.26, 0.33, 0.46, 1.0))
        self.fill_np = self.render.attachNewNode(self.fill_light)
        self.fill_np.setHpr(-138.0, -24.0, 0.0)
        self.render.setLight(self.fill_np)

        self.fog = Fog("sky_fog")
        self.fog.setColor(0.55, 0.76, 0.96)
        self.fog.setLinearRange(260.0, 720.0)
        self.render.setFog(self.fog)

    def set_lighting(self, mode="day"):
        """Switch scene lighting preset in-place (zero allocations, safe across episodes)."""
        key = str(mode or "day").lower()
        if key not in LIGHTING_PRESETS:
            key = "day"
        p = LIGHTING_PRESETS[key]
        self.lighting_mode = key

        sky = p["sky"]
        self.base.setBackgroundColor(*sky)
        for buf in self._camera_buffers:
            buf.setClearColor(sky)

        self.amb_light.setColor(Vec4(*p["ambient"]))
        self.sun_light.setColor(Vec4(*p["sun"]))
        self.sun_np.setHpr(*p["sun_hpr"])
        self.fill_light.setColor(Vec4(*p["fill"]))
        self.fill_np.setHpr(*p["fill_hpr"])
        self.fog.setColor(*p["fog_color"])
        self.fog.setLinearRange(*p["fog_range"])

        if hasattr(self, "road_node") and self.road_node is not None:
            self.road_node.setColorScale(*p["road_scale"])
        if hasattr(self, "ground_node") and self.ground_node is not None:
            self.ground_node.setColorScale(*p["ground_scale"])

        if key == "sunrise":
            if not hasattr(self, "sunrise_sky_node"):
                self._build_sunrise_sky()
            self.sunrise_sky_node.show()
        elif hasattr(self, "sunrise_sky_node"):
            self.sunrise_sky_node.hide()

        lights_on = bool(p["lights_on"])
        if hasattr(self, "streetlight_glow_node") and self.streetlight_glow_node is not None:
            if lights_on:
                self.streetlight_glow_node.show()
            else:
                self.streetlight_glow_node.hide()
        for lnode in self.racer_light_nodes.values():
            if lnode is not None:
                lnode.show() if lights_on else lnode.hide()
        for lnode in self.traffic_light_nodes.values():
            if lnode is not None:
                lnode.show() if lights_on else lnode.hide()
        for slight_np in self._ego_spotlights:
            if lights_on:
                self.render.setLight(slight_np)
            else:
                self.render.clearLight(slight_np)

    def _build_sunrise_sky(self):
        """Lightweight camera-centered sunrise dome, halo and sun (three draw calls)."""
        from panda3d.core import OmniBoundingVolume, Shader

        h, pitch, _ = LIGHTING_PRESETS["sunrise"]["sun_hpr"]
        hr, pr = math.radians(h), math.radians(pitch)
        to_sun = (math.sin(hr) * math.cos(pr), -math.cos(hr) * math.cos(pr), -math.sin(pr))
        self._sunrise_sun_dir = to_sun
        az = math.atan2(to_sun[1], to_sun[0])

        stops = [
            (-90.0, (0.80, 0.74, 0.69)),
            (-8.0, (0.89, 0.75, 0.62)),
            (0.0, (1.00, 0.77, 0.46)),
            (1.8, (0.99, 0.75, 0.54)),
            (3.8, (0.94, 0.71, 0.67)),
            (6.0, (0.81, 0.72, 0.78)),
            (8.5, (0.64, 0.72, 0.87)),
            (12.0, (0.52, 0.69, 0.89)),
            (20.0, (0.41, 0.63, 0.87)),
            (40.0, (0.31, 0.54, 0.82)),
            (90.0, (0.24, 0.45, 0.76)),
        ]

        def sky_color(elev, angle):
            col = stops[-1][1]
            for (e0, c0), (e1, c1) in zip(stops, stops[1:]):
                if elev <= e1:
                    t = max(0.0, min(1.0, (elev - e0) / (e1 - e0)))
                    col = tuple(c0[k] + (c1[k] - c0[k]) * t for k in range(3))
                    break
            # Broaden the warm glow along the horizon on the side of the rising sun.
            facing = (0.5 + 0.5 * math.cos(angle - az)) ** 3
            glow = 0.48 * facing * math.exp(-abs(elev) / 7.0)
            warm = (1.00, 0.80, 0.48)
            return tuple(col[k] + (warm[k] - col[k]) * glow for k in range(3)) + (1.0,)

        def point(elev, angle):
            e = math.radians(elev)
            return (math.cos(e) * math.cos(angle), math.cos(e) * math.sin(angle), math.sin(e))

        elevations = [-90.0, -35.0, -8.0, -3.0] + [i * 1.0 for i in range(0, 17)] + [20.0, 26.0, 34.0, 45.0, 60.0, 90.0]
        segs = 48
        dome = []
        for e0, e1 in zip(elevations, elevations[1:]):
            for i in range(segs):
                a0 = 2.0 * math.pi * i / segs
                a1 = 2.0 * math.pi * (i + 1) / segs
                dome.append(tuple((point(e, a), sky_color(e, a)) for e, a in
                                  ((e0, a0), (e0, a1), (e1, a1), (e1, a0))))

        # Local tangent basis around the direction of the sunrise light.
        sx, sy, sz = to_sun
        right = (-math.sin(az), math.cos(az), 0.0)
        up = (-sy * 0.0 - math.cos(az) * sz, -math.sin(az) * sz, math.cos(pr))

        def sun_point(radius_deg, angle):
            r, t = math.radians(radius_deg), angle
            return tuple(
                to_sun[k] * math.cos(r)
                + (right[k] * math.cos(t) + up[k] * math.sin(t)) * math.sin(r)
                for k in range(3)
            )

        halo = []
        rings = [0.0, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0, 14.0, 19.0, 25.0]
        hs = 40
        for r0, r1 in zip(rings, rings[1:]):
            def hc(r):
                if r >= 25.0:
                    alpha = 0.0
                else:
                    alpha = (0.62 * math.exp(-(r / 3.8) ** 2) + 0.25 * math.exp(-(r / 11.0) ** 2))
                    alpha *= 1.0 - (r / 25.0) ** 4
                return (1.0, 0.85, 0.55, alpha)
            for i in range(hs):
                t0, t1 = 2.0 * math.pi * i / hs, 2.0 * math.pi * (i + 1) / hs
                halo.append(((sun_point(r0, t0), hc(r0)), (sun_point(r0, t1), hc(r0)),
                             (sun_point(r1, t1), hc(r1)), (sun_point(r1, t0), hc(r1))))

        disc = []
        center_col = (1.0, 0.99, 0.88, 1.0)
        edge_col = (1.0, 0.94, 0.70, 1.0)
        fade_col = (1.0, 0.91, 0.64, 0.0)
        for i in range(hs):
            t0, t1 = 2.0 * math.pi * i / hs, 2.0 * math.pi * (i + 1) / hs
            for r0, r1, c0, c1 in ((0.0, 1.45, center_col, edge_col), (1.45, 1.80, edge_col, fade_col)):
                disc.append(((sun_point(r0, t0), c0), (sun_point(r0, t1), c0),
                             (sun_point(r1, t1), c1), (sun_point(r1, t0), c1)))

        shader = Shader.make(
            Shader.SL_GLSL,
            """#version 150
uniform mat4 p3d_ViewMatrix;
uniform mat4 p3d_ProjectionMatrix;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
out vec4 v_color;
void main() {
    vec3 d = mat3(p3d_ViewMatrix) * p3d_Vertex.xyz;
    gl_Position = p3d_ProjectionMatrix * vec4(d * 10.0, 1.0);
    v_color = p3d_Color;
}
""",
            """#version 150
in vec4 v_color;
out vec4 fragColor;
void main() {
    fragColor = v_color;
}
""",
        )
        root = self.render.attachNewNode("sunrise_sky")
        root.setShader(shader, 1)
        root.setLightOff(1)
        root.setFogOff(1)
        root.setTextureOff(1)
        root.setDepthWrite(False, 1)
        root.setDepthTest(False, 1)
        root.setTwoSided(True, 1)
        for order, (name, quads) in enumerate((("sunrise_dome", dome), ("sunrise_halo", halo), ("sunrise_sun", disc))):
            part = _make_colored_quad_strip(name, quads, two_sided=True)
            part.reparentTo(root)
            part.setBin("background", order, 1)
            part.node().setBounds(OmniBoundingVolume())
            part.node().setFinal(True)
            if order > 0:
                part.setTransparency(TransparencyAttrib.MAlpha, 1)
            else:
                part.setTransparency(TransparencyAttrib.MNone, 1)
        root.hide()
        self.sunrise_sky_node = root

    def _build_streetlights(self):
        """Build batched 3D roadside cobra-head streetlights + nighttime lamp glow & road light pools."""
        tr = self.track
        half_w = tr.width * 0.5
        n_lamps = 26
        pole_quads = []
        bulb_quads = []
        pool_quads = []

        base_col = (0.48, 0.50, 0.54, 1.0)
        pole_col = (0.24, 0.26, 0.30, 1.0)
        hood_col = (0.20, 0.22, 0.26, 1.0)
        bulb_col = (1.00, 0.94, 0.72, 1.0)

        for idx in range(n_lamps):
            s = (idx + 0.5) * (tr.length / n_lamps)
            x, y, h, nx, ny = tr.frame_at(s)
            side = 1.0 if (idx % 2 == 0) else -1.0
            pole_lat = side * (half_w + 3.8)
            px = x + nx * pole_lat
            py = y + ny * pole_lat

            # Inward vector toward road centerline: -side * (nx, ny)
            ix, iy = -side * nx, -side * ny
            inward_yaw = math.atan2(iy, ix) - math.pi * 0.5  # +Y local aligns with inward vector

            # Concrete pedestal + tapered metallic pole (6.2m height frames cobra heads in windshield)
            pole_quads.extend(_box_quads_world(px, py, 0.32, 0.46, 0.46, 0.64, base_col, inward_yaw))
            pole_quads.extend(_box_quads_world(px, py, 3.40, 0.18, 0.18, 5.80, pole_col, inward_yaw))

            # Curved/angled overhang arm extending 3.9m inward over road edge
            arm1_x, arm1_y = px + ix * 1.10, py + iy * 1.10
            pole_quads.extend(_box_quads_world(arm1_x, arm1_y, 6.26, 0.12, 2.30, 0.14, pole_col, inward_yaw))
            arm2_x, arm2_y = px + ix * 2.85, py + iy * 2.85
            pole_quads.extend(_box_quads_world(arm2_x, arm2_y, 6.46, 0.11, 1.75, 0.12, pole_col, inward_yaw))

            # Cobra-head lamp housing at tip (3.9m inward from pole -> right over the lane edge!)
            lx, ly = px + ix * 3.85, py + iy * 3.85
            pole_quads.extend(_box_quads_world(lx, ly, 6.42, 0.44, 0.98, 0.20, hood_col, inward_yaw))

            # Glowing lamp lens under cobra head (emissive, shown at night)
            bulb_quads.extend(_box_quads_world(lx, ly, 6.28, 0.36, 0.76, 0.11, bulb_col, inward_yaw))

            # Subtle vertical light cone mist under lamp + warm concentric road light pool
            cone_segs = 8
            r_top, r_bot = 0.24, 3.4
            z_top, z_bot = 6.22, 0.12
            c_top = (1.0, 0.92, 0.68, 0.14)
            c_bot = (1.0, 0.88, 0.58, 0.0)
            for k in range(cone_segs):
                a0 = 2.0 * math.pi * k / cone_segs
                a1 = 2.0 * math.pi * (k + 1) / cone_segs
                p0 = (lx + math.cos(a0) * r_top, ly + math.sin(a0) * r_top, z_top)
                p1 = (lx + math.cos(a1) * r_top, ly + math.sin(a1) * r_top, z_top)
                p2 = (lx + math.cos(a1) * r_bot, ly + math.sin(a1) * r_bot, z_bot)
                p3 = (lx + math.cos(a0) * r_bot, ly + math.sin(a0) * r_bot, z_bot)
                pool_quads.append(((p0, c_top), (p1, c_top), (p2, c_bot), (p3, c_bot)))

            # Road surface light pool centered under lamp over asphalt (z=0.036)
            pool_cx = x + nx * (side * (half_w - 1.2))
            pool_cy = y + ny * (side * (half_w - 1.2))
            rings = [(0.0, 2.8, 0.38, 0.24), (2.8, 6.2, 0.24, 0.09), (6.2, 9.5, 0.09, 0.0)]
            psegs = 12
            for r0, r1, al0, al1 in rings:
                c0 = (1.0, 0.90, 0.64, al0)
                c1 = (1.0, 0.86, 0.56, al1)
                for k in range(psegs):
                    a0 = 2.0 * math.pi * k / psegs
                    a1 = 2.0 * math.pi * (k + 1) / psegs
                    p0 = (pool_cx + math.cos(a0) * r0, pool_cy + math.sin(a0) * r0, 0.036)
                    p1 = (pool_cx + math.cos(a1) * r0, pool_cy + math.sin(a1) * r0, 0.036)
                    p2 = (pool_cx + math.cos(a1) * r1, pool_cy + math.sin(a1) * r1, 0.036)
                    p3 = (pool_cx + math.cos(a0) * r1, pool_cy + math.sin(a0) * r1, 0.036)
                    pool_quads.append(((p0, c0), (p1, c0), (p2, c1), (p3, c1)))

        self.streetlight_poles_node = _make_quad_strip("streetlight_poles", pole_quads, color=None, two_sided=False)
        self.streetlight_poles_node.reparentTo(self.render)

        self.streetlight_glow_node = self.render.attachNewNode("streetlight_glow")
        bulbs = _make_quad_strip("streetlight_bulbs", bulb_quads, color=None, two_sided=False)
        bulbs.setLightOff(1)
        bulbs.reparentTo(self.streetlight_glow_node)

        pools = _make_colored_quad_strip("streetlight_pools", pool_quads, two_sided=True)
        pools.setLightOff(1)
        pools.setTransparency(TransparencyAttrib.MAlpha)
        pools.setDepthWrite(False)
        pools.setBin("fixed", 20)
        pools.reparentTo(self.streetlight_glow_node)
        self.streetlight_glow_node.hide()

    def _attach_vehicle_lights(self, root, kind):
        """Attach lightweight emissive headlights, red taillights, and ground beam pool to a vehicle."""
        spec = _VEHICLE_LIGHT_SPEC.get(kind)
        if spec is None:
            return None
        L, W, hz, tz, single, beam_len = spec
        hl = L * 0.5
        lnode = root.attachNewNode("vehicle_lights")
        lnode.setLightOff(1)

        head_col = (1.00, 0.98, 0.88, 1.0)
        tail_col = (1.00, 0.08, 0.06, 1.0)
        xs = [0.0] if single else [-W * 0.34, W * 0.34]
        lamp_w = 0.22 if single else max(0.24, W * 0.17)
        lamp_h = 0.16 if single else 0.15

        # Emissive headlamp & taillight lenses
        lens_quads = []
        for lx in xs:
            lens_quads.extend(_box_quads_world(lx, hl + 0.02, hz - (0.08 if kind == "racer" else 0.0), lamp_w * 0.9, 0.07, lamp_h * 0.85, head_col))
            lens_quads.extend(_box_quads_world(lx, -hl - 0.04, tz, lamp_w * 1.2, 0.08, lamp_h * 1.2, tail_col))
        lenses = _make_quad_strip("vlights_lenses", lens_quads, color=None, two_sided=False)
        lenses.reparentTo(lnode)

        # Translucent forward headlight ground beam wedge + rear red glow halo
        beam_quads = []
        y0 = hl + 0.8
        y1 = hl + beam_len * 0.45
        y2 = hl + beam_len
        w0 = max(0.65, W * 0.55)
        w1 = max(2.2, W * 1.70)
        w2 = max(4.2, W * 2.95)
        c0 = (1.00, 0.97, 0.85, 0.24)
        c1 = (1.00, 0.96, 0.82, 0.13)
        c2 = (1.00, 0.94, 0.78, 0.00)
        beam_quads.append((
            ((-w0, y0, 0.045), c0), ((w0, y0, 0.045), c0),
            ((w1, y1, 0.045), c1), ((-w1, y1, 0.045), c1),
        ))
        beam_quads.append((
            ((-w1, y1, 0.045), c1), ((w1, y1, 0.045), c1),
            ((w2, y2, 0.045), c2), ((-w2, y2, 0.045), c2),
        ))
        # Subtle red taillight glow pool behind rear bumper
        rc0 = (1.00, 0.12, 0.08, 0.24)
        rc1 = (1.00, 0.08, 0.05, 0.00)
        rw0 = max(0.35, W * 0.45)
        rw1 = max(0.95, W * 0.95)
        beam_quads.append((
            ((-rw0, -hl - 0.1, 0.045), rc0), ((rw0, -hl - 0.1, 0.045), rc0),
            ((rw1, -hl - 3.2, 0.045), rc1), ((-rw1, -hl - 3.2, 0.045), rc1),
        ))
        beams = _make_colored_quad_strip("vlights_beams", beam_quads, two_sided=True)
        beams.setTransparency(TransparencyAttrib.MAlpha)
        beams.setDepthWrite(False)
        beams.setBin("fixed", 21)
        beams.reparentTo(lnode)

        return lnode

    def _build_environment(self):
        # Grass ground plane
        cm = CardMaker("ground")
        cm.setFrame(-420.0, 420.0, -420.0, 420.0)
        cm.setUvRange((0, 0), (50, 50))
        ground = self.render.attachNewNode(cm.generate())
        self.ground_node = ground
        ground.setP(-90.0)
        ground.setZ(-0.08)
        grass_tex = self._load_texture("grass1/GroundGrassGreen002_COL_1K.jpg")
        if grass_tex:
            ground.setTexture(grass_tex)
            ground.setColorScale(0.85, 0.95, 0.82, 1.0)
        else:
            ground.setColor(0.18, 0.48, 0.18, 1.0)

        # Roadside HD trees, bushes, and city/industrial buildings cleanly outside guardrails
        tr = self.track
        half_w = tr.width * 0.5
        tree_kinds = ("pine_tree", "spruce_tree", "birch_tree", "oak_tree")
        bush_kinds = ("bush", "berry_bush")
        bldg_kinds = ("apartment_building", "office_building", "harbor_warehouse", "factory")

        def _is_clear(px, py, margin):
            _, _, lat = tr.locate(px, py)
            return abs(lat) >= half_w + margin

        # Place trees along both sides of the circuit (outside guardrails, 12-26 m off centerline)
        n_trees = 34
        for idx in range(n_trees):
            s = (idx + 0.35) * (tr.length / n_trees)
            x, y, h, nx, ny = tr.frame_at(s)
            side = 1.0 if (idx % 2 == 0) else -1.0
            lat = side * (half_w + 9.5 + (idx % 4) * 3.8)
            tx, ty = x + nx * lat, y + ny * lat
            if not _is_clear(tx, ty, 8.8):
                continue
            kind = tree_kinds[idx % len(tree_kinds)]
            height = 5.5 + (idx % 5) * 1.1  # 5.5 m - 9.9 m realistic roadside trees
            node = build_scenery_model(self.loader, kind, height)
            node.setPos(tx, ty, 0.0)
            node.setH((idx * 53) % 360)
            node.reparentTo(self.render)

        # Place roadside bushes just outside guardrails (6.0-9.5 m beyond road edge)
        n_bushes = 26
        for idx in range(n_bushes):
            s = (idx + 0.65) * (tr.length / n_bushes)
            x, y, h, nx, ny = tr.frame_at(s)
            side = -1.0 if (idx % 2 == 0) else 1.0
            lat = side * (half_w + 6.2 + (idx % 3) * 1.4)
            bx, by = x + nx * lat, y + ny * lat
            if not _is_clear(bx, by, 5.6):
                continue
            kind = bush_kinds[idx % len(bush_kinds)]
            height = 0.95 + (idx % 4) * 0.24  # 0.95 m - 1.67 m shrubs
            node = build_scenery_model(self.loader, kind, height)
            node.setPos(bx, by, 0.0)
            node.setH((idx * 71) % 360)
            node.reparentTo(self.render)

        # Place city apartments, commercial offices, and industrial warehouses well back from road
        n_bldgs = 12
        for idx in range(n_bldgs):
            s = (idx + 0.15) * (tr.length / n_bldgs)
            x, y, h, nx, ny = tr.frame_at(s)
            side = 1.0 if (idx % 3 != 0) else -1.0
            lat = side * (half_w + 26.0 + (idx % 3) * 7.0)
            px, py = x + nx * lat, y + ny * lat
            if not _is_clear(px, py, 20.0):
                continue
            kind = bldg_kinds[idx % len(bldg_kinds)]
            if kind in ("apartment_building", "office_building"):
                height = 14.0 + (idx % 3) * 3.5  # 14 m - 21 m city buildings
            else:
                height = 9.0 + (idx % 3) * 2.5   # 9 m - 14 m industrial warehouses/factories
            node = build_scenery_model(self.loader, kind, height)
            node.setPos(px, py, 0.0)
            node.setH(math.degrees(h) + (90.0 if side > 0 else -90.0))
            node.reparentTo(self.render)

    def _build_track(self):
        tr = self.track
        half = tr.width / 2.0
        step = 3
        n = tr.n
        road_quads = []
        curb_quads = []
        line_quads = []
        rail_quads = []
        rail_off = half + 3.2

        def pt(i, lat, z=0.0):
            x, y, _, nx, ny = tr.frame_at((i % n) * tr.ds)
            return (x + nx * lat, y + ny * lat, z)

        s_acc = 0.0
        for k in range(0, n, step):
            k2 = (k + step) % n
            seg_len = step * tr.ds
            u0 = s_acc / 8.0
            u1 = (s_acc + seg_len) / 8.0
            s_acc += seg_len

            # Asphalt surface
            p0 = pt(k, -half, 0.0)
            p1 = pt(k, half, 0.0)
            p2 = pt(k2, half, 0.0)
            p3 = pt(k2, -half, 0.0)
            road_quads.append((p0, p1, p2, p3, (0.0, u0), (2.0, u0), (2.0, u1), (0.0, u1)))

            # Red/white raised curbs on both edges
            col_c = (0.88, 0.14, 0.14, 1.0) if ((k // (step * 2)) % 2 == 0) else (0.95, 0.95, 0.95, 1.0)
            for sgn in (-1.0, 1.0):
                in_lat = sgn * half
                out_lat = sgn * (half + 0.95)
                if sgn > 0:
                    curb_quads.append((pt(k, in_lat, 0.06), pt(k, out_lat, 0.08), pt(k2, out_lat, 0.08), pt(k2, in_lat, 0.06), col_c))
                else:
                    curb_quads.append((pt(k, out_lat, 0.08), pt(k, in_lat, 0.06), pt(k2, in_lat, 0.06), pt(k2, out_lat, 0.08), col_c))

            # Solid white edge stripes + dashed center line
            wcol = (0.95, 0.95, 0.95, 1.0)
            for sgn in (-1.0, 1.0):
                a_lat = sgn * (half - 0.30)
                b_lat = sgn * (half - 0.10)
                lo, hi = min(a_lat, b_lat), max(a_lat, b_lat)
                line_quads.append((pt(k, lo, 0.02), pt(k, hi, 0.02), pt(k2, hi, 0.02), pt(k2, lo, 0.02), wcol))
            if (k // (step * 4)) % 2 == 0:
                line_quads.append((pt(k, -0.10, 0.02), pt(k, 0.10, 0.02), pt(k2, 0.10, 0.02), pt(k2, -0.10, 0.02), (0.98, 0.92, 0.50, 1.0)))

            # Outer metallic guardrails (vertical ribbon at +/- rail_off)
            rcol = (0.76, 0.78, 0.82, 1.0)
            for sgn in (-1.0, 1.0):
                rl = sgn * rail_off
                rail_quads.append((pt(k, rl, 0.25), pt(k2, rl, 0.25), pt(k2, rl, 0.95), pt(k, rl, 0.95), rcol))

        road = _make_quad_strip("road", road_quads, with_uv=True, two_sided=True)
        asphalt_tex = self._load_texture("asphalt/diff_2k.png")
        if asphalt_tex:
            road.setTexture(asphalt_tex)
            road.setColorScale(0.72, 0.72, 0.75, 1.0)
        else:
            road.setColor(0.24, 0.24, 0.26, 1.0)
        road.reparentTo(self.render)
        self.road_node = road

        curbs = _make_quad_strip("curbs", curb_quads, color=None, two_sided=True)
        curbs.reparentTo(self.render)

        lines = _make_quad_strip("lines", line_quads, color=None, two_sided=True)
        lines.reparentTo(self.render)

        rails = _make_quad_strip("rails", rail_quads, color=None, two_sided=True)
        rails.reparentTo(self.render)

        # Checkered Start/Finish line + 3D Overhead Gantry Arch at s=0
        fx, fy, fh, fnx, fny = tr.frame_at(0.0)
        gantry = self.render.attachNewNode("finish_gantry")
        gantry.setPos(fx, fy, 0.0)
        gantry.setH(math.degrees(fh) - 90.0)
        n_sq = 10
        sq_w = tr.width / n_sq
        for row in range(2):
            for col in range(n_sq):
                c = (0.98, 0.98, 0.98, 1.0) if (row + col) % 2 == 0 else (0.06, 0.06, 0.06, 1.0)
                tile = _make_box("chk_%d_%d" % (row, col), sq_w, 1.1, 0.05, c)
                tile.setPos(-half + (col + 0.5) * sq_w, (row - 0.5) * 1.1, 0.03)
                tile.reparentTo(gantry)
        for sx in (-half - 1.2, half + 1.2):
            pillar = _make_box("pillar", 0.7, 0.7, 6.8, (0.85, 0.85, 0.88, 1.0))
            pillar.setPos(sx, 0.0, 3.4)
            pillar.reparentTo(gantry)
        beam = _make_box("beam", tr.width + 3.2, 1.0, 1.2, (0.85, 0.14, 0.14, 1.0))
        beam.setPos(0.0, 0.0, 6.5)
        beam.reparentTo(gantry)

    def _build_car(self, model_name, paint_rgba, is_racer=False):
        root = NodePath("car_" + model_name)
        body = self._load_model(os.path.join(model_name, "vehicle.gltf"))
        body.reparentTo(root)

        paint_nodes = []
        mat = Material("paint_" + model_name)
        mat.setBaseColor(paint_rgba)
        mat.setDiffuse(paint_rgba)
        mat.setAmbient(Vec4(paint_rgba.x * 0.45, paint_rgba.y * 0.45, paint_rgba.z * 0.45, 1.0))
        mat.setSpecular(Vec4(0.9, 0.9, 0.9, 1.0))
        mat.setShininess(64.0)

        if model_name == "ferra":
            targets = list(body.findAllMatches("**/body_carpaint*"))
            if targets:
                for t in targets:
                    t.setMaterial(mat, 1)
                    t.setColor(paint_rgba, 1)
                    paint_nodes.append(t)
            else:
                body.setColorScale(paint_rgba)
                paint_nodes.append(body)
            wheel_pos = [(-0.84, 1.33, 0.32, True), (0.84, 1.33, 0.32, False),
                         (-0.84, -1.30, 0.32, True), (0.84, -1.30, 0.32, False)]
        elif model_name == "130":
            targets = list(body.findAllMatches("**/body_body*"))
            if targets:
                for t in targets:
                    t.setMaterial(mat, 1)
                    t.setColor(paint_rgba, 1)
                    paint_nodes.append(t)
            else:
                body.setColorScale(paint_rgba)
                paint_nodes.append(body)
            wheel_pos = [(-0.82, 1.32, 0.34, True), (0.82, 1.32, 0.34, False),
                         (-0.82, -1.30, 0.34, True), (0.82, -1.30, 0.34, False)]
        elif model_name == "truck":
            # MetaDrive box truck: keep its own white/grey paint.
            wheel_pos = [(-1.0, 1.80, 0.45, True), (1.0, 1.80, 0.45, False),
                         (-1.0, -2.00, 0.45, True), (1.0, -2.00, 0.45, False)]
        else:
            body.setColorScale(paint_rgba)
            paint_nodes.append(body)
            wheel_pos = [(-0.78, 1.25, 0.36, True), (0.78, 1.25, 0.36, False),
                         (-0.78, -1.20, 0.36, True), (0.78, -1.20, 0.36, False)]

        # Attach 4 real 3D wheels
        wheels = []
        front_p = os.path.join(model_name, "right_tire_front.gltf")
        back_p = os.path.join(model_name, "right_tire_back.gltf")
        for idx, (wx, wy, wz, is_left) in enumerate(wheel_pos):
            wp = front_p if idx < 2 else back_p
            if os.path.exists(os.path.join(self.models_dir, wp)):
                pivot = root.attachNewNode("wheel_piv_%d" % idx)
                pivot.setPos(wx, wy, wz)
                tire = self._load_model(wp)
                if is_left:
                    tire.setH(180.0)
                tire.reparentTo(pivot)
                wheels.append((pivot, tire, idx < 2, is_left))

        return root, wheels, paint_nodes

    def _make_camera(self, name, w, h, fov=65.0, near=0.3, far=500.0):
        fb = FrameBufferProperties()
        fb.setRgbColor(True)
        fb.setDepthBits(16)
        wp = WindowProperties.size(w, h)
        buf = self.base.graphicsEngine.makeOutput(
            self.base.pipe, name, -2, fb, wp, GraphicsPipe.BFRefuseWindow, self.base.win.getGsg(), self.base.win
        )
        tex = Texture()
        buf.setClearColor((0.46, 0.74, 0.98, 1.0))
        buf.setClearColorActive(True)
        self._camera_buffers.append(buf)
        buf.addRenderTexture(tex, GraphicsOutput.RTMCopyRam)
        cam = self.base.makeCamera(buf)
        lens = cam.node().getLens()
        lens.setFov(fov)
        lens.setAspectRatio(float(w) / float(h))
        lens.setNearFar(near, far)
        return buf, tex, cam

    def _update_explosions(self, race_time, explosions):
        active_ids = set()
        for e in explosions:
            eid = e["id"]
            active_ids.add(eid)
            age = max(0.0, race_time - e["t0"])
            dur = e.get("duration", 2.2)
            u = min(1.0, age / max(0.05, dur))
            inten = e.get("intensity", 1.0)

            vis = self.exp_visuals.get(eid)
            if vis is None:
                root = self.render.attachNewNode("explosion_%d" % eid)
                root.setPos(e["x"], e["y"], e.get("z", 0.85))
                root.setLightOff(1)
                root.setTransparency(TransparencyAttrib.MAlpha)

                # Core white-hot flash
                core = self.sphere_proto.copyTo(root)
                core.setColor(1.0, 1.0, 0.85, 1.0)

                # 7 rolling fireball lobes
                lobes = []
                lobe_dirs = [
                    (0.0, 0.0, 0.6), (1.0, 0.2, 0.5), (-0.9, 0.4, 0.6),
                    (0.3, 1.0, 0.4), (-0.4, -0.9, 0.5), (0.7, -0.7, 0.8), (-0.6, 0.6, 1.1),
                ]
                for dx, dy, dz in lobe_dirs:
                    sp = self.sphere_proto.copyTo(root)
                    lobes.append((sp, dx, dy, dz))

                # Expanding shockwave ring on the road
                ring = self.ring_proto.copyTo(root)
                ring.setZ(-0.65)

                # 16 sparks flying outward in 3D parabolic arcs
                sparks = []
                for k in range(16):
                    ang = 2.0 * math.pi * k / 16.0 + (eid * 0.37)
                    spd = (9.0 + (k % 5) * 3.5) * inten
                    vz = (7.5 + (k % 4) * 2.8) * inten
                    sp = _make_box("spark_%d" % k, 0.35, 0.35, 0.35, (1.0, 0.85, 0.25, 1.0))
                    sp.reparentTo(root)
                    sparks.append((sp, math.cos(ang) * spd, math.sin(ang) * spd, vz))

                # 6 rising dark smoke puffs
                smokes = []
                smoke_dirs = [(0.4, 0.3, 1.0), (-0.5, 0.2, 1.2), (0.2, -0.5, 1.1), (-0.3, -0.4, 1.3), (0.0, 0.0, 1.5), (0.6, -0.1, 0.9)]
                for dx, dy, dz in smoke_dirs:
                    sm = self.sphere_proto.copyTo(root)
                    sm.setColor(0.18, 0.17, 0.17, 0.7)
                    smokes.append((sm, dx, dy, dz))

                vis = {"root": root, "core": core, "lobes": lobes, "ring": ring, "sparks": sparks, "smokes": smokes}
                self.exp_visuals[eid] = vis

            # Animate core flash (peaks early then fades)
            if u < 0.35:
                cu = u / 0.35
                cs = (0.8 + 4.2 * math.sin(cu * math.pi * 0.5)) * inten
                vis["core"].setScale(cs)
                vis["core"].setColor(1.0, 1.0, 0.85, max(0.0, 1.0 - cu * 0.9))
                vis["core"].show()
            else:
                vis["core"].hide()

            # Animate rolling fireball lobes
            fire_alpha = max(0.0, 1.0 - max(0.0, (u - 0.15) / 0.65))
            for i, (sp, dx, dy, dz) in enumerate(vis["lobes"]):
                if fire_alpha <= 0.02:
                    sp.hide()
                else:
                    sp.show()
                    grow = (0.7 + 3.4 * (u ** 0.55)) * inten
                    sp.setPos(dx * grow * 0.75, dy * grow * 0.75, dz * grow * 1.05)
                    sp.setScale(grow * (0.75 + 0.12 * (i % 3)))
                    g_col = max(0.12, 0.78 - u * 0.95)
                    b_col = max(0.0, 0.25 - u * 0.5)
                    sp.setColor(1.0, g_col, b_col, fire_alpha)

            # Animate shockwave ring
            if u < 0.45:
                ru = u / 0.45
                rad = (1.5 + 14.0 * ru) * inten
                vis["ring"].setScale(rad, rad, 1.0)
                vis["ring"].setColor(1.0, 0.85, 0.35, max(0.0, 0.95 * (1.0 - ru)))
                vis["ring"].show()
            else:
                vis["ring"].hide()

            # Animate sparks with gravity
            for sp, vx, vy, vz in vis["sparks"]:
                t = age
                sz = vz * t - 0.5 * 14.0 * t * t
                if sz < -0.7 or u > 0.75:
                    sp.hide()
                else:
                    sp.show()
                    sp.setPos(vx * t, vy * t, sz)
                    sp.setHpr(t * 280.0, t * 190.0, 0.0)
                    sp.setColor(1.0, max(0.3, 0.95 - u), 0.15, max(0.0, 1.0 - u / 0.75))

            # Animate rising dark smoke plume
            smoke_a = 0.0 if u < 0.1 else (min(1.0, (u - 0.1) / 0.25) * max(0.0, 1.0 - max(0.0, (u - 0.55) / 0.45)) * 0.72)
            for sm, dx, dy, dz in vis["smokes"]:
                if smoke_a <= 0.02:
                    sm.hide()
                else:
                    sm.show()
                    rise = (1.0 + 7.5 * u) * inten
                    sm.setPos(dx * rise * 0.55, dy * rise * 0.55, dz * rise)
                    sm.setScale((1.2 + 3.2 * u) * inten)
                    sm.setColor(0.18, 0.17, 0.17, smoke_a)

        # Remove expired explosion nodes
        for eid in list(self.exp_visuals.keys()):
            if eid not in active_ids:
                self.exp_visuals[eid]["root"].removeNode()
                del self.exp_visuals[eid]

    def sync(self, race):
        snap = race.snapshot()
        # Update racers
        for slot in ("A", "B"):
            r = snap["racers"][slot]
            node = self.racer_nodes[slot]
            node.setPos(r["x"], r["y"], 0.0)
            h_deg = math.degrees(r["heading"]) - 90.0
            if r["crashed"]:
                node.setHpr(h_deg, 6.0, 10.0)
                charred = Vec4(0.18, 0.16, 0.16, 1.0)
                for pn in self.racer_paint_nodes[slot]:
                    pn.setColor(charred, 1)
            else:
                node.setHpr(h_deg, 0.0, 0.0)
                col = self.racer_base_color[slot]
                for pn in self.racer_paint_nodes[slot]:
                    pn.setColor(col, 1)

            spin_deg = -math.degrees(r["wheel_spin"])
            steer_deg = -math.degrees(r["steer"] * 0.45)
            for pivot, tire, is_front, is_left in self.racer_wheels[slot]:
                pivot.setH(steer_deg if is_front else 0.0)
                tire.setP(-spin_deg if is_left else spin_deg)

            # Position windshield & 4 UDP cameras on this car
            ch, sh = math.cos(r["heading"]), math.sin(r["heading"])
            # Subtle camera shake if just crashed
            shake_z = 0.0
            if r["crashed"] and r["crash_timer"] > 1.7:
                shake_z = 0.18 * math.sin(race.time * 55.0)
            cx = r["x"] + ch * 0.35
            cy = r["y"] + sh * 0.35
            cz = 1.28 + shake_z
            _, _, wcam = self.wind_cams[slot]
            wcam.setPos(cx, cy, cz)
            wcam.setHpr(h_deg, -4.5, 0.0)

            yaw_offsets = {"front": 0.0, "left": 90.0, "right": -90.0, "rear": 180.0}
            for cid, dyaw in yaw_offsets.items():
                _, _, ucam = self.udp_cams[slot][cid]
                ucam.setPos(r["x"], r["y"], 1.32)
                ucam.setHpr(h_deg + dyaw, -4.0, 0.0)

        # Update yellow traffic cars
        for c in snap["traffic"]:
            node = self.traffic_nodes.get(c["id"])
            if node is not None:
                node.setPos(c["x"], c["y"], 0.0)
                node.setHpr(math.degrees(c["heading"]) - 90.0, 0.0, 0.0)
                spin_deg = -math.degrees((c["s"] / 0.34) % (2.0 * math.pi))
                for pivot, tire, _, is_left in self.traffic_wheels[c["id"]]:
                    tire.setP(-spin_deg if is_left else spin_deg)

        # Update 3D explosions
        self._update_explosions(race.time, snap["explosions"])

        # Render all buffers in one pass
        self.base.graphicsEngine.renderFrame()
        if not self._rendered_once:
            self.base.graphicsEngine.renderFrame()
            self._rendered_once = True

    @staticmethod
    def _tex_to_rgb(tex):
        raw = tex.getRamImageAs("RGB")
        w, h = tex.getXSize(), tex.getYSize()
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
        return np.flipud(arr).copy()

    def birdseye_rgb(self):
        return self._tex_to_rgb(self.bird_tex)

    def windshield_rgb(self, slot):
        return self._tex_to_rgb(self.wind_cams[slot][1])

    def udp_camera_rgb(self, slot, cam_id):
        return self._tex_to_rgb(self.udp_cams[slot][cam_id][1])

    def destroy(self):
        try:
            self.base.destroy()
        except Exception:
            pass

