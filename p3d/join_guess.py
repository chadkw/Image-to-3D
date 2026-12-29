"""Experiment: join trusted measurements and a fitted AI guess into one closed mesh.

python p3d/join_guess.py WORK FITTED.ply OUT_WORK [--surface FILE.npz] [--res 260]
1. Bend the guess smoothly so it passes through the trusted points and touches the outlines. How stiffly it bends is
   chosen on held-back photos, then the bend is redone with all photos.
2. On a grid, shift the surface locally onto the trusted points, and cut away what lies outside the outlines or below the table.
3. Label every vertex: 0 measured, 1 filled (set by outlines or the table), 2 AI-guessed.
Writes OUT_WORK/mesh/{mesh.ply, filled.npy, labels.npy, table.json, info.json}, so scale.py can run on it.
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, open3d as o3d, scipy.sparse as sp, trimesh
from scipy import ndimage
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from skimage import measure
from common import load_cameras, table_plane
from fit_guess import Shape, contour
from trusted import load_views, look, project, trusted_points


def o3(v, f):
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))


def bend(G, F, P, N, views, size, stiff, plane, rounds=5):
    """Returns G moved. Unknown: one 3D shift per vertex; neighbours must shift alike."""
    E = trimesh.Trimesh(G, F, process=False).edges_unique
    n = len(G)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    L = sp.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A - sp.eye(n)
    # Link the two sides of thin walls, so that pulling one side into place moves the other too instead of tearing the wall.
    vn = trimesh.Trimesh(G, F, process=False).vertex_normals
    hit = Shape(G, F).s.cast_rays(o3d.core.Tensor(np.hstack([G - 1e-3 * size * vn, -vn]).astype(np.float32)))
    t, tri = hit["t_hit"].numpy(), hit["primitive_ids"].numpy().astype(np.int64)
    i = np.flatnonzero(t < 0.1 * size)
    Q = G[i] - (1e-3 * size + t[i])[:, None] * vn[i]
    b = np.clip(np.nan_to_num(trimesh.triangles.points_to_barycentric(G[F[tri[i]]], Q), nan=1 / 3), 0, 1); b /= b.sum(1, keepdims=True)
    k = np.arange(len(i))
    T = sp.csr_matrix((np.r_[np.ones(len(i)), -b.ravel()], (np.r_[k, np.repeat(k, 3)], np.r_[i, F[tri[i]].ravel()])), (len(i), n))
    S = sp.kron(stiff * (L.T @ L) + 1e-5 * sp.eye(n) + 0.3 * (T.T @ T), sp.eye(3)).tocsc()
    # Nothing can be below the table: lift those parts of the guess up to it.
    low = G @ plane[0] + plane[1]; b = np.flatnonzero(low < 0)
    B = sp.csr_matrix((np.tile(plane[0], len(b)), (np.repeat(np.arange(len(b)), 3), (b[:, None] * 3 + np.arange(3)).ravel())), (len(b), 3 * n))
    S, lift = (S + B.T @ B).tocsc(), B.T @ -low[b]
    near = 0.05 * size                       # turning a normal right round counts like this distance
    U = np.zeros_like(G)
    for _ in range(rounds):
        W = G + U
        tm = trimesh.Trimesh(W, F, process=False)
        s, fi = trimesh.sample.sample_surface(tm, 60000, seed=0)
        fn = tm.face_normals[fi]
        gap, j = cKDTree(np.hstack([s, near * fn])).query(np.hstack([P, near * N]), workers=4)
        ok = (gap < 0.08 * size) & ((fn[j] * N).sum(1) > 0.5)
        X, nn, r, f = s[j[ok]], fn[j[ok]], ((P - s[j])[ok] * fn[j[ok]]).sum(1), fi[j[ok]]
        w = np.full(len(r), n / len(P))
        sh = Shape(W, F); cx, ce, cg = [], [], []
        for v in views:
            a, b, c = contour(sh, v, 4); cx.append(a); ce.append(b); cg.append(c)
        cx, ce, cg = map(np.concatenate, (cx, ce, cg))
        q = sh.s.compute_closest_points(o3d.core.Tensor(cx.astype(np.float32)))["primitive_ids"].numpy().astype(int)
        X, nn, r, f = np.r_[X, cx], np.r_[nn, cg], np.r_[r, -ce], np.r_[f, q]
        w = np.r_[w, np.full(len(ce), 0.3 * n / len(ce))] * np.minimum(1, 0.003 * size / np.maximum(np.abs(r), 1e-9))
        b = np.clip(trimesh.triangles.points_to_barycentric(W[F[f]], X), 0, 1); b = np.nan_to_num(b, nan=1 / 3); b /= b.sum(1, keepdims=True)
        rows = np.repeat(np.arange(len(r)), 9)
        cols = (F[f][:, :, None] * 3 + np.arange(3)).reshape(-1)
        J = sp.csr_matrix(((b[:, :, None] * nn[:, None]).reshape(-1), (rows, cols)), (len(r), 3 * n))
        r = r + J @ U.ravel()                 # solve for the whole shift, so stiffness never fades
        U = splu((J.T @ sp.diags(w) @ J + S).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(J.T @ (w * r) + lift).reshape(-1, 3)
    return G + U


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("guess", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--surface", type=Path); a.add_argument("--res", type=int, default=260)
    a.add_argument("--reuse-bend", action="store_true", help="skip the bending if OUT_WORK/mesh/bent.npz exists")
    a = a.parse_args(); t0 = time.time()
    cams = load_cameras(a.work)
    V = load_views(a.work, cams, a.surface or a.work / "surface")
    P, D, I, _ = trusted_points(V, 5, 0.002, stride=2)
    pn, pd, _ = table_plane(np.load(a.work / "cameras/points.npy"), cams)
    size = np.percentile(P @ pn + pd, 99.5)
    # Normals of the measured points, from their neighbours, facing the camera that saw them.
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.015 * size, 40))
    N = np.asarray(pc.normals).copy(); N[(N * D).sum(1) < 0] *= -1
    held = np.arange(len(V)) % 4 == 3
    rng = np.random.default_rng(0)
    def pick(k, m):
        i = np.flatnonzero(k); i = rng.choice(i, min(m, len(i)), replace=False); return P[i], N[i]

    g = trimesh.load(a.guess, process=True)
    co = o3(g.vertices, g.faces).simplify_quadric_decimation(12000)
    co.remove_duplicated_vertices(); co.remove_degenerate_triangles(); co.remove_unreferenced_vertices()
    G, F = np.asarray(co.vertices), np.asarray(co.triangles)
    Pa, Na = pick(~held[I], 20000); Pb, Nb = pick(held[I], 20000)
    tv, hv = [v for v, h in zip(V, held) if not h][::2], [v for v, h in zip(V, held) if h]

    def trial(stiff):
        W = bend(G, F, Pa, Na, tv, size, stiff, (pn, pd), 4); s = Shape(W, F)
        p = np.minimum(np.linalg.norm(s.closest(Pb)[0] - Pb, axis=1), 0.03 * size).mean()
        e = np.mean([np.abs(contour(s, v, 4)[1]).mean() for v in hv])
        return float((p + e) / size * 100)
    ladder, saved = [1, 10, 100, 1000], a.out / "mesh/bent.npz"
    if a.reuse_bend and saved.exists():
        z = np.load(saved); W, F, sc = z["W"], z["F"], z["sc"]; stiff = ladder[int(np.argmin(sc))]
    else:
        with ThreadPoolExecutor(4) as ex:
            sc = list(ex.map(trial, ladder))
        stiff = ladder[int(np.argmin(sc))]
        Pc, Nc = pick(np.ones(len(P), bool), 30000)
        W = bend(G, F, Pc, Nc, V[::2], size, stiff, (pn, pd))
        saved.parent.mkdir(parents=True, exist_ok=True); np.savez(saved, W=W, F=F, sc=sc)
    t1 = time.time()

    # Signed distance to the bent guess, on a grid. Votes along several rays shrug off small cracks in the guess.
    lo, hi = W.min(0) - 0.03 * size, W.max(0) + 0.03 * size
    step = (hi - lo).max() / a.res
    dim = np.ceil((hi - lo) / step).astype(int) + 1
    X = (np.stack(np.meshgrid(*[np.arange(k) for k in dim], indexing="ij"), -1) * step + lo).astype(np.float32)
    sh = Shape(W, F)
    phi = sh.s.compute_distance(o3d.core.Tensor(X)).numpy() * np.where(sh.s.compute_occupancy(o3d.core.Tensor(X), nsamples=5).numpy() > 0, -1, 1)
    loops = {}
    def count(name, q):                       # tunnels in the largest piece, after each step
        l, _ = ndimage.label(np.pad(q < 0, 1)); loops[name] = int(1 - measure.euler_number(l == np.bincount(l.ravel())[1:].argmax() + 1, connectivity=1))
    count("bent guess", phi)
    # Shift locally onto the measurements.
    pi = (P - lo) / step
    r = ndimage.map_coordinates(phi, pi.T, order=1, mode="nearest")
    grad = np.stack([ndimage.map_coordinates(phi, (pi + e).T, order=1, mode="nearest") - ndimage.map_coordinates(phi, (pi - e).T, order=1, mode="nearest") for e in np.eye(3)], 1)
    grad /= np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-9)
    good = (np.abs(r) < 4 * step) & ((grad * N).sum(1) > 0.5)
    c = np.clip(np.round(pi[good]).astype(int), 0, dim - 1)
    num, den = np.zeros(dim, np.float32), np.zeros(dim, np.float32)
    np.add.at(num, tuple(c.T), r[good]); np.add.at(den, tuple(c.T), 1)
    num, den = (ndimage.gaussian_filter(q, 2, truncate=3) for q in (num, den))
    phi = phi - num / (den + 0.02)
    count("shifted", phi)
    # Outlines and table. Two photos must agree before an outline cuts anything.
    band = np.abs(phi) < 6 * step
    def outline(Q, slack):
        o1 = np.full(len(Q), -1e9, np.float32); o2 = o1.copy()
        def one(v):
            uv, z = project(v, Q); s = look(v["sd"], v, uv)
            return np.where((z > 0) & np.isfinite(s), (s - slack) * z / v["K"][0, 0], -1e9).astype(np.float32)
        with ThreadPoolExecutor(6) as ex:
            for i in range(0, len(V), 6):
                for o in ex.map(one, V[i:i + 6]):
                    o2 = np.maximum(o2, np.minimum(o1, o)); o1 = np.maximum(o1, o)
        return o2
    val = phi.copy()
    val[band] = np.maximum(val[band], outline(X[band].astype(float), 2.0))
    count("outlines", val)
    val = np.maximum(val, -(X @ pn + pd))
    count("table", val)
    val = ndimage.gaussian_filter(np.pad(val, 1, constant_values=step * 5), 0.7)
    lab, _ = ndimage.label(val < 0); val[(val < 0) & (lab != np.bincount(lab.ravel())[1:].argmax() + 1)] = 0.05 * step
    air, _ = ndimage.label(val >= 0); val[(val >= 0) & (air != air[0, 0, 0])] = -0.05 * step   # sealed bubbles
    v, f, _, _ = measure.marching_cubes(val, 0.0)
    m = trimesh.Trimesh((v - 1) * step + lo, f[:, ::-1], process=True)
    if m.volume < 0:
        m.invert()
    from manifold3d import Manifold, Mesh
    s = Manifold(Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))).simplify(step * 0.05).to_mesh()
    t = trimesh.Trimesh(np.asarray(s.vert_properties)[:, :3], np.asarray(s.tri_verts), process=True)
    if t.is_watertight:
        m = t
    # Labels.
    vn = m.vertex_normals
    q = cKDTree(P[good]).query(m.vertices, k=8, distance_upper_bound=2.5 * step, workers=6)
    idx = np.minimum(q[1], good.sum() - 1)
    agree = (np.isfinite(q[0]) & ((N[good][idx] * vn[:, None]).sum(-1) > 0.5)).sum(1)
    by_outline = (outline(np.asarray(m.vertices), 0.0) > -1.5 * step) | (np.abs(m.vertices @ pn + pd) < 1.5 * step)
    labels = np.where(agree >= 4, 0, np.where(by_outline, 1, 2)).astype(np.uint8)
    out = a.out / "mesh"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "field.npz", val=val.astype(np.float32), lo=lo - step, step=step)
    m.export(out / "mesh.ply"); np.save(out / "labels.npy", labels); np.save(out / "filled.npy", labels != 0)
    (out / "table.json").write_text(json.dumps({"normal": pn.tolist(), "offset": pd}))
    fl = np.median(labels[m.faces], 1); ar = m.area_faces
    far = np.linalg.norm(Shape(np.asarray(m.vertices), np.asarray(m.faces)).closest(P)[0] - P, axis=1) / size * 100
    info = {"closed": bool(m.is_watertight), "through_holes": int((2 - m.euler_number) // 2), "triangles": len(m.faces),
            "held_back_gap_pct": round(float(min(sc)), 3), "tunnels_after_step": loops, "stiffness": stiff, "held_back_gap_pct_by_stiffness": dict(zip(map(str, ladder), np.round(np.array(sc), 3).tolist())),
            "area_share": {k: round(float(ar[fl == i].sum() / ar.sum()), 3) for i, k in enumerate(("measured", "filled", "ai_guessed"))},
            "trusted_points_kept_share": round(float(good.mean()), 3), "gap_to_trusted_points_pct_of_height": {"median": round(float(np.median(far)), 3), "p95": round(float(np.percentile(far, 95)), 3)},
            "cube_size": float(step), "seconds_bend": round(t1 - t0, 1), "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1)); print(a.guess.stem, json.dumps(info))


if __name__ == "__main__":
    main()
