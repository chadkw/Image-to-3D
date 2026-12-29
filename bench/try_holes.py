"""Finish a saved block of cubes with the photo-based hole check, then size and score it.
python bench/try_holes.py RUN_WITH_FIELD SOURCE_WORK OUT --height-mm N --truth TRUTH.ply [--holes FILE] [--size-only]
--size-only uses the old rule (mesh.py) instead, for comparison. Needs trusted points, so SOURCE_WORK holds surface_masked.npz.
"""
import argparse, collections, json, subprocess, sys, time
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from skimage import measure
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "p3d"), str(R / "bench")]
from common import load_cameras
from holes import check_holes
from trusted import load_views, trusted_points

p = argparse.ArgumentParser(); p.add_argument("run", type=Path); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
p.add_argument("--height-mm", required=True); p.add_argument("--truth", type=Path, required=True); p.add_argument("--holes"); p.add_argument("--masks", type=Path, help="use these outlines instead"); a = p.parse_args()
t0 = time.time(); (a.out / "mesh").mkdir(parents=True, exist_ok=True)
z = np.load(a.run / "mesh/field.npz"); val, lo, step = z["val"], z["lo"], float(z["step"])
V = load_views(a.src, load_cameras(a.src), a.src / "surface_masked.npz", a.masks)
P, D, _, _ = trusted_points(V, 5, 0.002, stride=2)
import open3d as o3d
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(3 * step, 40))
N = np.asarray(pc.normals).copy(); N[(N * D).sum(1) < 0] *= -1
old = trimesh.load(a.run / "mesh/mesh.ply", process=False); lf = a.run / "mesh/labels.npy"
lab = np.load(lf) if lf.exists() else np.load(a.run / "mesh/filled.npy").astype(np.uint8); tree = cKDTree(old.vertices)
ai = None
if lf.exists():
    ai = np.zeros(val.shape, bool); near = np.argwhere(np.abs(val) < 6 * step)
    ai[tuple(near.T)] = lab[tree.query(near * step + lo, workers=4)[1]] == 2
info = json.loads((a.run / "mesh/info.json").read_text()) if (a.run / "mesh/info.json").exists() else {}
new, rep = check_holes(val, lo, step, V, P, N, ai, too_plain=bool(info.get("too_plain")))
v, f, _, _ = measure.marching_cubes(np.pad(new, 1, constant_values=float(np.abs(val).max())), 0.0)
m = trimesh.Trimesh((v - 1) * step + lo, f[:, ::-1], process=True)
if m.volume < 0: m.invert()
from manifold3d import Manifold, Mesh
for g in (0.05, 0.1, 0.2):
    s = Manifold(Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))).simplify(step * g).to_mesh()
    t = trimesh.Trimesh(np.asarray(s.vert_properties)[:, :3], np.asarray(s.tri_verts), process=True)
    t = max(t.split(only_watertight=False), key=lambda q: abs(q.volume))
    if t.is_watertight: m = t; break
l = lab[tree.query(m.vertices)[1]]
m.export(a.out / "mesh/mesh.ply"); np.save(a.out / "mesh/labels.npy", l); np.save(a.out / "mesh/filled.npy", l != 0)
(a.out / "mesh/table.json").write_text((a.run / "mesh/table.json").read_text())
c = collections.Counter(f"{i['what']}: {i['decision']} ({i['why']})" for i in rep["items"])
rep["summary"] = dict(c); rep["seconds"] = round(time.time() - t0, 1); (a.out / "holes_report.json").write_text(json.dumps(rep, indent=1))
subprocess.run([sys.executable, R / "p3d/scale.py", a.out, "--height-mm", a.height_mm], check=True, stdout=subprocess.DEVNULL)
import score as S
r = S.score(trimesh.load(a.out / "final/object.ply"), trimesh.load(a.truth), holes=json.loads(Path(a.holes).read_text()) if a.holes else None)
(a.out / "score.json").write_text(json.dumps(r, indent=1))
print(a.out.parent.name, a.out.name, "| mean/p95", r["result_to_truth_mm"], r["truth_to_result_mm"], "| holes", r["through_holes"], "open", r.get("known_holes_open"), "closed", r["closed"], "| not examined", rep["not_examined"], "|", rep["seconds"], "s\n  ", json.dumps(rep["summary"]))
