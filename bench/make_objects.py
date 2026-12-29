"""Create the true shapes for the test bench in data/bench/truth, in mm, sitting on z = 0.

Sources
  mug    test_objects/mug.ply (this repo)
  box    made here: 100 x 60 x 40 mm, sharp edges
  bust   "marble_bust_01" by Rico Cilliers, Poly Haven, CC0 (public domain), scaled to 150 mm tall
"""
import json, sys, urllib.request
from pathlib import Path
import numpy as np, trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/bench/truth"


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "photo3d-bench"}), timeout=60).read()


def bust():
    d = OUT / "source_bust"
    d.mkdir(parents=True, exist_ok=True)
    f = json.loads(fetch("https://api.polyhaven.com/files/marble_bust_01"))["gltf"]["1k"]["gltf"]
    (d / "bust.gltf").write_bytes(fetch(f["url"]))
    name = next(k for k in f["include"] if k.endswith(".bin"))
    (d / Path(name).name).write_bytes(fetch(f["include"][name]["url"]))
    g = json.loads((d / "bust.gltf").read_text())
    # Geometry only: drop materials so no picture files are needed.
    for k in ("materials", "textures", "images", "samplers"):
        g.pop(k, None)
    for m in g["meshes"]:
        for p in m["primitives"]:
            p.pop("material", None)
    (d / "bust.gltf").write_text(json.dumps(g))
    m = trimesh.load(d / "bust.gltf").to_geometry()
    m = trimesh.Trimesh(m.vertices, m.faces)
    m.merge_vertices()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))  # y-up to z-up
    m.apply_scale(150 / m.extents[2])
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mug = trimesh.load(ROOT / "test_objects/mug.ply")
    mug.apply_scale(1000)
    for name, m in {"mug": mug, "box": trimesh.creation.box((100, 60, 40)), "bust": bust()}.items():
        lo, hi = m.bounds
        m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
        assert m.is_watertight and m.is_winding_consistent and m.volume > 0, name
        m.export(OUT / f"{name}.ply")
        print(name, "size mm", m.extents.round(2), "triangles", len(m.faces), "through-holes", (2 - m.euler_number) // 2)


if __name__ == "__main__":
    main()
