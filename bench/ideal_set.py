"""Work folder with PERFECT cameras, outlines and distances for a test set, made from the true shape. Tests later stages alone.
python bench/ideal_set.py SET OUT   (distances get 0.05 mm of noise)"""
import json, sys
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
from score import Surface
ROOT = Path(__file__).resolve().parents[1]
S, out = sys.argv[1], Path(sys.argv[2]); T = json.loads((ROOT / f"data/bench/sets/{S}/true_cameras.json").read_text())
w, h, f = T["width"], T["height"], T["focal"]; obj = trimesh.load(ROOT / f"data/bench/truth/{S.split('_')[0]}.ply"); s = Surface(obj)
for d in ("cameras", "masks"): (out / d).mkdir(parents=True, exist_ok=True)
rng, cams, depth = np.random.default_rng(0), {}, {}
g = np.stack(np.meshgrid((np.arange(w) + .5 - w / 2) / f, (np.arange(h) + .5 - h / 2) / f), -1).reshape(-1, 2); g = np.hstack([g, np.ones((len(g), 1))])
for n, c in T["cameras"].items():
    R, t = np.array(c["R"]), np.array(c["t"])
    z = s.first_hit(-R.T @ t, g @ R).reshape(h, w); m = np.isfinite(z)      # rays have unit depth, so this is distance along the axis
    Image.fromarray(m.astype(np.uint8) * 255).save(out / f"masks/{n[:-4]}.png")
    depth[n[:-4]] = np.where(m, np.where(m, z, 0) + rng.normal(0, .05, z.shape), 0).astype(np.float32)
    cams[n] = {"K": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], "R": c["R"], "t": c["t"], "width": w, "height": h}
(out / "cameras/cameras.json").write_text(json.dumps({"images": cams})); np.savez_compressed(out / "surface_masked.npz", **depth)
r = obj.bounding_sphere.primitive.radius
table = np.c_[rng.uniform(-1.6 * r, 1.6 * r, (30000, 2)), rng.normal(0, .02, 30000)]
np.save(out / "cameras/points.npy", np.concatenate([table, trimesh.sample.sample_surface(obj, 6000, seed=0)[0]])); (out / "run.json").write_text("{}")
