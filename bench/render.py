"""Render test photos with Blender's Cycles (pip package bpy, GPL; used only for testing).

python render.py OBJECT textured|plain [--views 60] [--only 0,20,40]
Writes data/bench/sets/OBJECT_LOOK/photos/*.jpg and true_cameras.json (mm, COLMAP axes).
"""
import argparse, json, math
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
U = 0.01  # Blender units per mm
W, H, FOCAL_PX = 1600, 1200, 1500.0


def nodes_for(name, build):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    build(n, l, next(x for x in n if x.type == "BSDF_PRINCIPLED"))
    return m


def noise(n, l, coord, scale, detail):
    t = n.new("ShaderNodeTexNoise")
    t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = scale, detail
    l.new(coord, t.inputs["Vector"])
    return t.outputs[0]


def ramp(n, l, src, stops):
    r = n.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for x, (p, c) in zip(e, stops):
        x.position, x.color = p, (*c, 1)
    l.new(src, r.inputs[0])
    return r.outputs[0]


def mix(n, l, a, b, f, mode="MIX"):
    m = n.new("ShaderNodeMixRGB")
    m.blend_type = mode
    m.inputs[0].default_value = f
    l.new(a, m.inputs[1]); l.new(b, m.inputs[2])
    return m.outputs[0]


def object_material(look):
    def build(n, l, bsdf):
        bsdf.inputs["Roughness"].default_value = 0.85
        bsdf.inputs["Specular IOR Level"].default_value = 0.2
        if look == "plain":
            bsdf.inputs["Base Color"].default_value = (0.72, 0.70, 0.66, 1)
            return
        # Speckled stoneware: broad glaze patches plus fine speckle.
        c = n.new("ShaderNodeTexCoord").outputs["Object"]
        patches = ramp(n, l, noise(n, l, c, 3.0, 6), [(0.35, (0.10, 0.17, 0.24)), (0.5, (0.45, 0.33, 0.20)), (0.65, (0.75, 0.68, 0.55))])
        speck = ramp(n, l, noise(n, l, c, 45.0, 3), [(0.38, (0.12, 0.10, 0.09)), (0.5, (0.8, 0.8, 0.8)), (0.62, (1, 1, 1))])
        l.new(mix(n, l, patches, speck, 0.8, "MULTIPLY"), bsdf.inputs["Base Color"])
    return nodes_for("object", build)


def mat_material():
    def build(n, l, bsdf):
        bsdf.inputs["Roughness"].default_value = 0.9
        c = n.new("ShaderNodeTexCoord").outputs["Object"]
        v = n.new("ShaderNodeTexVoronoi")
        v.inputs["Scale"].default_value = 6.0
        l.new(c, v.inputs["Vector"])
        fine = ramp(n, l, noise(n, l, c, 20.0, 5), [(0.4, (0.05, 0.05, 0.06)), (0.6, (0.9, 0.88, 0.8))])
        l.new(mix(n, l, v.outputs["Color"], fine, 0.6), bsdf.inputs["Base Color"])
    return nodes_for("mat", build)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("object"); a.add_argument("look", choices=["textured", "plain"])
    a.add_argument("--views", type=int, default=60); a.add_argument("--only", default="")
    a = a.parse_args()
    out = ROOT / f"data/bench/sets/{a.object}_{a.look}"
    (out / "photos").mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    bpy.ops.wm.ply_import(filepath=str(ROOT / f"data/bench/truth/{a.object}.ply"))
    ob = bpy.context.object
    ob.scale = (U,) * 3
    bpy.ops.object.transform_apply(scale=True)
    size = np.array(ob.dimensions) / U
    ob.data.materials.clear(); ob.data.materials.append(object_material(a.look))
    bpy.ops.mesh.primitive_plane_add(size=600 * U)
    bpy.context.object.data.materials.append(mat_material())

    sc.world = bpy.data.worlds.new("w"); sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.88, 1, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.5
    for loc, power, s in [((400, -300, 600), 260, 300), ((-500, 200, 450), 110, 400)]:
        d = bpy.data.lights.new("l", "AREA"); d.energy, d.size = power, s * U
        o = bpy.data.objects.new("l", d); sc.collection.objects.link(o)
        o.location = Vector(loc) * U
        o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler()

    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.sensor_width = 36; cam.data.lens = FOCAL_PX / W * 36; cam.data.clip_start = 0.01
    r = sc.render
    r.engine = "CYCLES"; r.resolution_x, r.resolution_y = W, H
    r.image_settings.file_format = "JPEG"; r.image_settings.quality = 95
    r.use_persistent_data = True
    sc.cycles.samples = 24; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 5
    sc.view_settings.view_transform = "Standard"

    rng = np.random.default_rng(7)
    radius = np.linalg.norm(size) / 2
    dist = radius * FOCAL_PX / (0.40 * H)  # object's bounding sphere fills about 80% of photo height
    only = {int(x) for x in a.only.split(",") if x}
    cams, shots, rings = {}, [], [12, 38, 63]
    per = a.views // 3
    for i in range(a.views):
        ring, k = divmod(i, per)
        el = math.radians(rings[ring] + rng.uniform(-3, 3))
        az = 2 * math.pi * (k + ring / 3) / per + rng.uniform(-0.04, 0.04)
        target = np.array([0, 0, size[2] / 2]) + rng.uniform(-4, 4, 3)
        C = target + dist * rng.uniform(0.95, 1.05) * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        z = (target - C) / np.linalg.norm(target - C)
        x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])  # world to camera: x right, y down, z forward
        name = f"{i:03d}.jpg"
        cams[name] = {"R": R.tolist(), "t": (-R @ C).tolist()}
        M = np.eye(4); M[:3, :3] = R.T @ np.diag([1, -1, -1]); M[:3, 3] = C * U
        shots.append((i, out / "photos" / name, M.tolist()))
    (out / "true_cameras.json").write_text(json.dumps({"width": W, "height": H, "focal": FOCAL_PX, "cameras": cams}))
    for i, path, M in shots:
        if (not only or i in only) and not path.exists():
            cam.matrix_world = Matrix(M)
            r.filepath = str(path)
            bpy.ops.render.render(write_still=True)


main()
