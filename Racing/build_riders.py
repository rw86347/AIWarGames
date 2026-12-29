#!/usr/bin/env python3
"""Bake the rigged pedestrian humans into static, lightweight riding poses.

Coordinates below are simulator coordinates: +Y forward, +Z up, metres.
"""
import copy
import json
import os
import struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "assets", "models", "hd_pack")

DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
      5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# glTF <-> Panda3D. The same mapping converts in either direction.
C = np.array([[-1., 0, 0], [0, 0, 1], [0, 1, 0]])


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    n = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20:20+n]), raw[28+n:]


def acc(j, b, i):
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(DT[a["componentType"]])
    n = NC[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    x = np.ndarray((a["count"], n), dtype=dt, buffer=b, offset=off,
                   strides=(v.get("byteStride", dt.itemsize*n), dt.itemsize)).copy()
    if a.get("normalized"):
        x = x.astype(float) / np.iinfo(dt).max
    return x


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-12)


def between(a, b):
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.9999:
        axis = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < .8 else [0, 1, 0]))
        return 2*np.outer(axis, axis)-np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k@k / (1+c)


def rx(deg):
    # Positive angle tilts the upward axis toward +Y (forward).
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])


def rz(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def ik(start, target, a, b, pole):
    dvec = np.asarray(target, float)-start
    d = np.linalg.norm(dvec)
    direction = unit(dvec)
    reach = min(max(d, abs(a-b)+1e-4), a+b-1e-4)
    along = (a*a-b*b+reach*reach)/(2*reach)
    h = np.sqrt(max(0, a*a-along*along))
    p = np.asarray(pole, float)
    p = unit(p-direction*np.dot(p, direction))
    mid = start + direction*along + p*h
    end = start + direction*reach
    return mid, end, d-(a+b)


CONFIG = {
    "motorcycle": {
        "source": "pedestrian_man.glb", "height": 1.75,
        "hip": (0, -0.36, 0.935), "lean": 22,
        "grips": {1: (.355, .179, 1.078), -1: (-.355, .179, 1.078)},
        # Desired ankle positions.
        "ankles": {1: (.285, -.19, .385), -1: (-.285, -.19, .385)},
    },
    "bicycle": {
        "source": "pedestrian_woman.glb", "height": 1.75,
        "hip": (0, -.315, 1.125), "lean": 30,
        "grips": {1: (.295, .092, 1.087), -1: (-.295, .092, 1.087)},
        # Ball of each foot rests on its pedal.
        "ankles": {1: (.150, .005, .365), -1: (-.150, -.325, .365)},
    },
}


def build(kind):
    cfg = CONFIG[kind]
    j, b = load(os.path.join(PACK, cfg["source"]))
    skin = j["skins"][0]
    joints = skin["joints"]
    names = [j["nodes"][i]["name"] for i in joints]
    idx = {n: k for k, n in enumerate(names)}
    ib = acc(j, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    bind = np.linalg.inv(ib)
    rest = {n: C @ bind[k, :3, 3] for k, n in enumerate(names)}
    mesh = j["meshes"][0]
    heights = np.concatenate([acc(j, b, p["attributes"]["POSITION"])[:, 1] for p in mesh["primitives"]])
    scale = cfg["height"] / float(heights.max()-heights.min())

    rot = {}
    pos = {}
    pos["Hips"] = np.array(cfg["hip"], float)
    lean = cfg["lean"]
    rot["Hips"] = rx(lean*.35)
    rot["Spine"] = rx(lean*.65)
    rot["Chest"] = rx(lean)
    rot["Neck"] = rx(lean*.45)
    rot["Head"] = rx(3)

    def place(child, parent):
        pos[child] = pos[parent] + rot[parent] @ ((rest[child]-rest[parent])*scale)

    for child, parent in [("Spine","Hips"),("Chest","Spine"),("Neck","Chest"),("Head","Neck")]:
        place(child, parent)

    for side in ("L", "R"):
        s = -1 if side == "L" else 1  # glTF +X becomes simulator -X
        ua, la, ha = "UpperArm_"+side, "LowerArm_"+side, "Hand_"+side
        ul, ll, ft = "UpperLeg_"+side, "LowerLeg_"+side, "Foot_"+side
        place(ua, "Chest")
        place(ul, "Hips")

        arm1 = np.linalg.norm(rest[la]-rest[ua])*scale
        arm2 = np.linalg.norm(rest[ha]-rest[la])*scale
        grip = np.array(cfg["grips"][s], float)
        # Stop the wrist just before the grip so the palm lands on the handle.
        wrist = grip + np.array([0, -.075, .018])
        for _ in range(3):
            elbow, end, excess = ik(pos[ua], wrist, arm1, arm2, (s*.8, -.25, -1))
            wrist = grip - unit(grip-elbow)*.073 + np.array([0, 0, .012])
        elbow, end, excess = ik(pos[ua], wrist, arm1, arm2, (s*.8, -.25, -1))
        pos[la], pos[ha] = elbow, end
        rot[ua] = between(rest[la]-rest[ua], elbow-pos[ua])
        rot[la] = between(rest[ha]-rest[la], end-elbow)
        hand_pts = []
        for pr in mesh["primitives"]:
            at = pr["attributes"]
            js, ws = acc(j,b,at["JOINTS_0"]), acc(j,b,at["WEIGHTS_0"])
            w = np.sum(ws*(js == idx[ha]), axis=1)
            vv = acc(j,b,at["POSITION"]) @ C.T
            hand_pts.append(vv[w > .7])
        hp = np.concatenate(hand_pts)
        hand_dir = hp.mean(0)-rest[ha]
        rot[ha] = between(hand_dir, grip-end)

        leg1 = np.linalg.norm(rest[ll]-rest[ul])*scale
        leg2 = np.linalg.norm(rest[ft]-rest[ll])*scale
        ankle = np.array(cfg["ankles"][s], float)
        knee, foot, lex = ik(pos[ul], ankle, leg1, leg2,
                             (s*(.65 if kind=="motorcycle" else .12), 1, .15))
        pos[ll], pos[ft] = knee, foot
        rot[ul] = between(rest[ll]-rest[ul], knee-pos[ul])
        rot[ll] = between(rest[ft]-rest[ll], foot-knee)
        rot[ft] = rz(-s*6) @ rx(-18 if kind == 'bicycle' else -5)
        print(kind, side, "shoulder", np.round(pos[ua],3), "elbow", np.round(elbow,3),
              "wrist", np.round(end,3), "arm excess", round(excess,3),
              "knee", np.round(knee,3), "foot", np.round(foot,3), "leg excess", round(lex,3))

    sim_mats = []
    for n in names:
        r = rot[n]
        m = np.eye(4)
        m[:3,:3] = r*scale
        m[:3,3] = pos[n] - (r*scale)@rest[n]
        sim_mats.append(m)

    out = {
        "asset": copy.deepcopy(j["asset"]),
        "scene": 0,
        "scenes": [{"nodes":[0]}],
        "nodes": [{"name":kind+"_human_rider","mesh":0}],
        "meshes": [{"name":kind+"_human_rider","primitives":[]}],
        "materials": copy.deepcopy(j["materials"]),
        "buffers": [], "bufferViews": [], "accessors": [],
        "images": [], "textures": [], "samplers": copy.deepcopy(j.get("samplers",[{}])),
    }
    binary = bytearray()

    def view(data, target=None):
        while len(binary)%4:
            binary.append(0)
        v = {"buffer":0, "byteOffset":len(binary), "byteLength":len(data)}
        if target: v["target"] = target
        binary.extend(data)
        out["bufferViews"].append(v)
        return len(out["bufferViews"])-1

    def add(array, typ, component=5126, target=34962):
        array = np.ascontiguousarray(array, dtype=DT[component])
        a = {"bufferView":view(array.tobytes(),target), "componentType":component,
             "count":len(array), "type":typ}
        if typ == "VEC3":
            a["min"] = array.min(0).tolist()
            a["max"] = array.max(0).tolist()
        out["accessors"].append(a)
        return len(out["accessors"])-1

    all_points = []
    for pr in mesh["primitives"]:
        at = pr["attributes"]
        v = acc(j,b,at["POSITION"]).astype(float) @ C.T
        n = acc(j,b,at["NORMAL"]).astype(float) @ C.T
        js = acc(j,b,at["JOINTS_0"]).astype(int)
        ws = acc(j,b,at["WEIGHTS_0"]).astype(float)
        ws /= np.maximum(ws.sum(1,keepdims=True),1e-9)
        pv = np.zeros_like(v)
        pn = np.zeros_like(n)
        for c in range(4):
            for k, m in enumerate(sim_mats):
                mask = js[:,c] == k
                if not np.any(mask): continue
                w = ws[mask,c,None]
                pv[mask] += w*(v[mask]@m[:3,:3].T+m[:3,3])
                pn[mask] += w*(n[mask]@m[:3,:3].T)
        pn /= np.maximum(np.linalg.norm(pn,axis=1,keepdims=True),1e-9)
        all_points.append(pv)
        attrs = {
            "POSITION": add(pv@C.T,"VEC3"),
            "NORMAL": add(pn@C.T,"VEC3"),
        }
        if "TEXCOORD_0" in at:
            attrs["TEXCOORD_0"] = add(acc(j,b,at["TEXCOORD_0"]),"VEC2")
        indices = acc(j,b,pr["indices"]).ravel()
        out["meshes"][0]["primitives"].append({
            "attributes":attrs,
            "indices":add(indices.reshape(-1,1),"SCALAR",5125,34963),
            "material":pr["material"], "mode":4,
        })

    # Keep only the albedo textures used by the simulator.
    texture_map, image_map = {}, {}
    def keep_texture(info):
        ti = info["index"]
        if ti not in texture_map:
            t = copy.deepcopy(j["textures"][ti])
            im = t["source"]
            if im not in image_map:
                image = copy.deepcopy(j["images"][im])
                bv = j["bufferViews"][image["bufferView"]]
                start = bv.get("byteOffset",0)
                image["bufferView"] = view(b[start:start+bv["byteLength"]])
                image_map[im] = len(out["images"])
                out["images"].append(image)
            t["source"] = image_map[im]
            texture_map[ti] = len(out["textures"])
            out["textures"].append(t)
        info["index"] = texture_map[ti]

    for m in out["materials"]:
        for key in ("normalTexture","occlusionTexture","emissiveTexture"):
            m.pop(key,None)
        pbr = m.get("pbrMetallicRoughness",{})
        pbr.pop("metallicRoughnessTexture",None)
        if "baseColorTexture" in pbr:
            keep_texture(pbr["baseColorTexture"])

    while len(binary)%4: binary.append(0)
    out["buffers"] = [{"byteLength":len(binary)}]
    js = json.dumps(out,separators=(",",":")).encode()
    js += b" "*((-len(js))%4)
    raw = struct.pack("<III",0x46546C67,2,12+8+len(js)+8+len(binary))
    raw += struct.pack("<II",len(js),0x4E4F534A)+js
    raw += struct.pack("<II",len(binary),0x004E4942)+bytes(binary)
    path = os.path.join(PACK,kind+"_rider.glb")
    with open(path,"wb") as f: f.write(raw)
    pts = np.concatenate(all_points)
    
    print(kind,"saved",path,len(raw),"bounds",np.round(pts.min(0),3),np.round(pts.max(0),3))


if __name__ == "__main__":
    for kind in CONFIG:
        build(kind)
