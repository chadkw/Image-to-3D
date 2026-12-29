"""Test object with holes of known size: data/bench/truth/holes.ply (mm, z up) and holes_list.json. For testing whether small holes survive.

An upright plate, 130 x 8 x 62 mm, on a foot. Two rows of five through holes, 1, 2, 3, 5 and 10 mm wide: one row straight
(level), one row sloping down 38 degrees towards the back. Three dents, 3, 5 and 10 mm wide and 4 mm deep, that do not go through.
"""
import json
from pathlib import Path
import numpy as np, trimesh
from manifold3d import Manifold, Mesh

OUT = Path(__file__).resolve().parents[1] / "data/bench/truth"
SIZES = [1, 2, 3, 5, 10]


def man(m):
    return Manifold(Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))


def rod(width, p, d, length):
    d = np.array(d, float) / np.linalg.norm(d)
    m = trimesh.creation.cylinder(width / 2, length, sections=48)
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], d)); m.apply_translation(p)
    return man(m)


plate = trimesh.creation.box((130, 8, 62)); plate.apply_translation([0, 0, 31])
foot = trimesh.creation.box((130, 40, 8)); foot.apply_translation([0, 0, 4])
body, holes = man(plate) + man(foot), []
s = np.radians(38)
for x, w in zip([-52, -38, -22, -3, 20], SIZES):
    for kind, z, d in (("straight", 49.0, [0, 1, 0]), ("angled", 28.0, [0, np.cos(s), -np.sin(s)])):   # front is y = -4
        body -= rod(w, [x, 0, z], d, 60 if kind == "straight" else 24)
        holes.append({"kind": kind, "width": w, "point": [x, 0.0, z], "direction": [float(v) for v in d], "through": True})
for z, w in zip([22, 34, 50], [3, 5, 10]):
    body -= rod(w, [47, -4, z], [0, 1, 0], 8)
    holes.append({"kind": "dent", "width": w, "point": [47.0, -2.0, float(z)], "direction": [0.0, 1.0, 0.0], "through": False})
m = body.to_mesh()
m = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=True)
n = (2 - m.euler_number) // 2
assert m.is_watertight and m.volume > 0 and n == 10, (m.is_watertight, n)
m.export(OUT / "holes.ply"); (OUT / "holes_list.json").write_text(json.dumps(holes, indent=1))
print("size mm", m.extents.round(2), "triangles", len(m.faces), "through-holes", n)
