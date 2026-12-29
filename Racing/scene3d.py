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


class Scene3D:
    """Offscreen Panda3D scene using MetaDrive's real 3D car models and textures."""

    def __init__(self, track, traffic_plan, bird_size=(1120, 400), wind_size=(540, 240), udp_size=(160, 120), randomize_traffic_colors=False):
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
        self.assets_dir = os.path.join(os.path.dirname(metadrive.__file__), "assets")
        self.models_dir = os.path.join(self.assets_dir, "models")
        self.tex_dir = os.path.join(self.assets_dir, "textures")

        self._setup_lighting()
        self._build_environment()
        self._build_track()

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

        # Build predetermined traffic: yellow cars plus the mixed traffic types
        self.traffic_nodes = {}
        self.traffic_wheels = {}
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
        amb = AmbientLight("ambient")
        amb.setColor(Vec4(0.28, 0.30, 0.34, 1.0))
        self.render.setLight(self.render.attachNewNode(amb))

        sun = DirectionalLight("sun")
        sun.setColor(Vec4(1.18, 1.12, 0.98, 1.0))
        sun_np = self.render.attachNewNode(sun)
        sun_np.setHpr(42.0, -48.0, 0.0)
        self.render.setLight(sun_np)

        fill = DirectionalLight("fill")
        fill.setColor(Vec4(0.26, 0.33, 0.46, 1.0))
        fill_np = self.render.attachNewNode(fill)
        fill_np.setHpr(-138.0, -24.0, 0.0)
        self.render.setLight(fill_np)

        fog = Fog("sky_fog")
        fog.setColor(0.55, 0.76, 0.96)
        fog.setLinearRange(260.0, 720.0)
        self.render.setFog(fog)

    def _build_environment(self):
        # Grass ground plane
        cm = CardMaker("ground")
        cm.setFrame(-420.0, 420.0, -420.0, 420.0)
        cm.setUvRange((0, 0), (50, 50))
        ground = self.render.attachNewNode(cm.generate())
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

