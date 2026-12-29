"""Error of a joined mesh per label: python bench/score_labels.py WORK TRUTH.ply   (after scale.py). Also saves a coloured copy."""
import json, sys
from pathlib import Path
import numpy as np, trimesh
import score as S
w = Path(sys.argv[1]); truth = trimesh.load(sys.argv[2]); f = w / "final/object_measured.ply"; m = trimesh.load(f if f.exists() else w / "final/object.ply", process=False)
lab = np.load(w / "mesh/labels.npy"); assert len(lab) == len(m.vertices)
np.random.seed(0)
p, f = trimesh.sample.sample_surface(m, 100000, seed=1); p = np.asarray(p)
# Same alignment as score.py: move and turn only.
pt = np.asarray(trimesh.sample.sample_surface(truth, 100000, seed=0)[0]); tru, res = S.Surface(truth), S.Surface(m)
best = None
for t in np.arange(0, 2 * np.pi, np.pi / 12):
    M = np.eye(4); M[:3, :3] = [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
    M[:3, 3] = truth.bounds.mean(0) - M[:3, :3] @ m.bounds.mean(0)
    x = S.icp(p[:1500], res, pt[:1500], tru, M, 10)
    best = x if best is None or x[1] < best[1] else best
M, _ = S.plane_icp(p[:20000], res, pt[:20000], tru, best[0])
e = tru.dist(S.apply(M, p)); l = np.median(lab[m.faces[f]], 1)
r = {k: {"area_share": round(float((l == i).mean()), 3), "mean": round(float(e[l == i].mean()), 3), "p95": round(float(np.percentile(e[l == i], 95)), 3), "max": round(float(e[l == i].max()), 2)}
     for i, k in enumerate(("measured", "filled", "ai_guessed")) if (l == i).any()}
r["all"] = {"mean": round(float(e.mean()), 3), "p95": round(float(np.percentile(e, 95)), 3)}
(w / "score_labels.json").write_text(json.dumps(r, indent=1)); print(w.name, json.dumps(r))
m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.array([[190, 190, 190, 255], [70, 130, 230, 255], [230, 120, 30, 255]], np.uint8)[lab])
m.export(w / "final/object_labels.ply")
