"""Experiment: move, turn and resize an AI-guessed shape to match the outlines and the trusted measured points.

python p3d/fit_guess.py WORK GUESS.ply OUT_DIR [--surface FILE.npz]
Every 4th photo is held back: it takes no part in the fit and is only used to judge it. Writes OUT/NAME.json and OUT/NAME.ply
(the largest piece of the guess, in the cameras' units).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, open3d as o3d, trimesh
from common import load_cameras, table_plane
from trusted import load_views, look, project, trusted_points


class Shape:
    def __init__(self, v, f):
        self.s = o3d.t.geometry.RaycastingScene()
        self.s.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    def closest(self, p):
        r = self.s.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
        return r["points"].numpy().astype(float), r["primitive_normals"].numpy().astype(float)
    def render(self, v, step):
        """Outline of the shape at 1/step size. Returns mask and the 3D points hit, for the crop used."""
        us, vs = np.arange(step / 2, v["w"], step), np.arange(step / 2, v["h"], step)
        g = np.stack(np.meshgrid(us, vs), -1)
        d = np.concatenate([(g - v["K"][:2, 2]) / [v["K"][0, 0], v["K"][1, 1]], np.ones((*g.shape[:2], 1))], -1) @ v["R"]
        t = self.s.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(v["C"], d.shape), d], -1).astype(np.float32)))["t_hit"].numpy()
        return np.isfinite(t), v["C"] + d * np.where(np.isfinite(t), t, 0)[..., None]


def contour(shape, v, step):
    """3D points on the shape's visible edge in this photo, their pixel error, and the 3D direction that raises it."""
    hit, X = shape.render(v, step)
    e = np.zeros_like(hit); e[1:-1, 1:-1] = hit[1:-1, 1:-1] & ~(hit[:-2, 1:-1] & hit[2:, 1:-1] & hit[1:-1, :-2] & hit[1:-1, 2:])
    X = X[e]
    uv, z = project(v, X)
    s = look(v["sd"], v, uv) + step / 2                   # edge pixels sit half a step inside the edge on average
    gx = (look(v["sd"], v, uv + [2, 0]) - look(v["sd"], v, uv - [2, 0])) / 4
    gy = (look(v["sd"], v, uv + [0, 2]) - look(v["sd"], v, uv - [0, 2])) / 4
    n = gx[:, None] * v["R"][0] + gy[:, None] * v["R"][1]
    L = np.linalg.norm(n, axis=1)
    ok = np.isfinite(s) & (L > 0.3)
    return X[ok], (s * z / v["K"][0, 0])[ok], (n / np.maximum(L, 1e-9)[:, None])[ok]


def iou(shape, v, step):
    hit, _ = shape.render(v, step)
    m = v["mask"][step // 2::step, step // 2::step][:hit.shape[0], :hit.shape[1]]
    hit = hit[:m.shape[0], :m.shape[1]]
    return (hit & m).sum() / (hit | m).sum()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("guess", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--surface", type=Path)
    a = a.parse_args(); t0 = time.time()
    cams = load_cameras(a.work)
    V = load_views(a.work, cams, a.surface or a.work / "surface")
    P, _, I, _ = trusted_points(V, 5, 0.002, stride=3)
    n, d, _ = table_plane(np.load(a.work / "cameras/points.npy"), cams)
    held = np.arange(len(V)) % 4 == 3
    train, test = [v for v, h in zip(V, held) if not h], [v for v, h in zip(V, held) if h]
    rng = np.random.default_rng(0)
    pick = lambda q, k: q[rng.choice(len(q), min(k, len(q)), replace=False)]
    Pa, Pb = pick(P[~held[I]], 8000), pick(P[held[I]], 8000)

    m = trimesh.load(a.guess, process=True)
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    m.update_faces(lab == np.bincount(lab).argmax()); m.remove_unreferenced_vertices()
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces)).simplify_quadric_decimation(30000)
    G, F = np.asarray(o.vertices), np.asarray(o.triangles)

    # Start: stand the guess (y up) on the table with the measured height, then try 36 turns.
    up = trimesh.geometry.align_vectors([0, 1, 0], n)[:3, :3]
    h = P @ n + d; size = np.percentile(h, 99.5)
    k = size / np.ptp(G[:, 1]); mid = (np.percentile(P, 1, 0) + np.percentile(P, 99, 0)) / 2
    mid = mid + n * (size / 2 - (mid @ n + d))
    gm = (G.min(0) + G.max(0)) / 2
    starts = []
    for ang in np.arange(36) * np.pi / 18:
        R = trimesh.transformations.rotation_matrix(ang, n)[:3, :3] @ up
        M = np.eye(4); M[:3, :3] = k * R; M[:3, 3] = mid - k * R @ gm
        s = Shape(G @ M[:3, :3].T + M[:3, 3], F)
        starts.append((np.mean([iou(s, v, 16) for v in train[::4]]), M))
    starts.sort(key=lambda x: -x[0])

    def refine(M, iters, step, views):
        for it in range(iters):
            s = Shape(G @ M[:3, :3].T + M[:3, 3], F)
            c, nn = s.closest(Pa)
            A, r, N = [c], [((c - Pa) * nn).sum(1)], [nn]
            gap = [np.linalg.norm(c - Pa, axis=1)]
            for v in views:
                X, e, g = contour(s, v, step)
                A.append(X); r.append(e); N.append(g); gap.append(np.abs(e))
            w = [np.full(len(A[0]), 1 / len(A[0])), np.full(sum(map(len, A[1:])), 1 / max(1, sum(map(len, A[1:]))))]
            A, r, N, gap, w = map(np.concatenate, (A, r, N, gap, w))
            w = np.sqrt(w * np.minimum(1, 0.01 * size / np.maximum(gap, 1e-9)))
            o0 = A.mean(0)
            J = np.hstack([np.cross(A - o0, N), N, ((A - o0) * N).sum(1, keepdims=True)])
            x = np.linalg.lstsq(J * w[:, None], -r * w, rcond=None)[0]
            th = np.linalg.norm(x[:3])
            D = trimesh.transformations.rotation_matrix(th, x[:3]) if th > 1e-12 else np.eye(4)
            D[:3, :3] *= np.exp(x[6]); D[:3, 3] = o0 + x[3:6] - D[:3, :3] @ o0
            M = D @ M
        return M

    def judge(M, views, pts):
        s = Shape(G @ M[:3, :3].T + M[:3, 3], F)
        e = np.concatenate([np.abs(contour(s, v, 4)[1]) for v in views])
        p = np.linalg.norm(s.closest(pts)[0] - pts, axis=1)
        return {"overlap": round(float(np.mean([iou(s, v, 4) for v in views])), 4), "outline_gap_pct_of_height": round(float(e.mean() / size * 100), 3),
                "point_gap_pct_of_height": round(float(p.mean() / size * 100), 3), "point_gap_p95_pct": round(float(np.percentile(p, 95) / size * 100), 3)}

    best = None
    for q, M in starts[:4]:
        M = refine(M, 15, 8, train[::3])
        s = np.mean([iou(Shape(G @ M[:3, :3].T + M[:3, 3], F), v, 8) for v in train[::3]])
        if best is None or s > best[0]:
            best = (s, M)
    M = refine(best[1], 15, 4, train)
    r = {"guess": str(a.guess), "matrix": M.tolist(), "fitted": judge(M, train, Pa), "held_back": judge(M, test, Pb), "seconds": round(time.time() - t0, 1)}
    r["score"] = r["held_back"]["outline_gap_pct_of_height"] + r["held_back"]["point_gap_pct_of_height"]  # lower is better
    a.out.mkdir(parents=True, exist_ok=True)
    m.apply_transform(M); m.export(a.out / f"{a.guess.stem}.ply")
    (a.out / f"{a.guess.stem}.json").write_text(json.dumps(r, indent=1)); print(a.guess.stem, json.dumps({k: r[k] for k in ("fitted", "held_back", "score", "seconds")}))


if __name__ == "__main__":
    main()
