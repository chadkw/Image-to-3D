"""Score any mesh against a true shape, in mm.

python bench/score.py RESULT.ply TRUTH.ply [--cameras true_cameras.json] [--holes holes.json] [--json out.json]

Alignment: the result is only moved and turned onto the truth (ICP from 48 starting turns, best kept). It is NOT
resized, so any size error counts as error. Size error is also reported alone, from a second fit that may resize.
With --cameras, truth areas that no photo could see are also left out in a separate figure.
"""
import argparse, itertools, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, open3d as o3d, trimesh


class Surface:
    def __init__(self, m):
        self.s = o3d.t.geometry.RaycastingScene()
        self.s.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    def closest(self, p):
        r = self.s.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
        return r["points"].numpy().astype(float), r["primitive_normals"].numpy().astype(float)
    def dist(self, p):
        return np.linalg.norm(self.closest(p)[0] - p, axis=1)
    def first_hit(self, o, d):
        return self.s.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(o, d.shape), d], 1).astype(np.float32)))["t_hit"].numpy()


def fit(a, b, scale):
    ma, mb = a.mean(0), b.mean(0)
    U, D, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    k = (D * np.diag(S)).sum() / ((a - ma) ** 2).sum() if scale else 1.0
    M = np.eye(4); M[:3, :3] = k * R; M[:3, 3] = mb - k * R @ ma
    return M


def apply(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


def icp(pr, res, pt, tru, M, iters, scale=False):
    """Two-way ICP, ignoring the worst 10% of pairs, so unseen areas pull less on the fit."""
    for _ in range(iters):
        q = apply(M, pr)
        b1 = tru.closest(q)[0]
        Mi = np.linalg.inv(M)
        a2 = res.closest(apply(Mi, pt))[0]
        A, B = np.concatenate([pr, a2]), np.concatenate([b1, pt])
        r = np.linalg.norm(apply(M, A) - B, axis=1)
        k = r <= np.quantile(r, 0.9)
        M = fit(A[k], B[k], scale)
    return M, float(r.mean())  # judged on every pair, so a flipped handle cannot hide


def plane_icp(pr, res, pt, tru, M, iters=40, scale=False):
    """Refine a fit by distance to the surface along its normal. Much faster than point pairs on round shapes."""
    for _ in range(iters):
        q = apply(M, pr)
        b1, n1 = tru.closest(q)
        a2, n2 = res.closest(apply(np.linalg.inv(M), pt))
        k = np.cbrt(np.linalg.det(M[:3, :3]))
        A, B = np.concatenate([q, apply(M, a2)]), np.concatenate([b1, pt])
        N = np.concatenate([n1, n2 @ (M[:3, :3] / k).T])
        # Large gaps count less but are never dropped: a mug's handle is a small share of its surface, yet it is the
        # only part that shows which way the mug faces.
        gap = np.linalg.norm(A - B, axis=1)
        w = np.sqrt(np.minimum(1, 0.5 / np.maximum(gap, 1e-9)))[:, None]
        c = A.mean(0)
        J = np.hstack([np.cross(A - c, N), N] + ([((A - c) * N).sum(1, keepdims=True)] if scale else []))
        x = np.linalg.lstsq(J * w, ((B - A) * N).sum(1) * w[:, 0], rcond=1e-9)[0]
        ang = np.linalg.norm(x[:3])
        D = trimesh.transformations.rotation_matrix(ang, x[:3]) if ang > 1e-15 else np.eye(4)
        D[:3, :3] *= np.exp(x[6]) if scale else 1
        D[:3, 3] = c + x[3:6] - D[:3, :3] @ c
        M = D @ M
        if np.abs(x[:3]).max() < 1e-7 and np.abs(x[3:6]).max() < 1e-5:
            break
    q = apply(M, pr)
    return M, float((tru.dist(q).mean() + res.dist(apply(np.linalg.inv(M), pt)).mean()) / 2)


def seen(points, normals, surf, cams):
    ok = np.zeros(len(points), int)
    K = cams["focal"]
    for c in cams["cameras"].values():
        R, t = np.array(c["R"]), np.array(c["t"])
        C, x = -R.T @ t, points @ R.T + t
        inside = (np.abs(x[:, 0] / x[:, 2] * K) < cams["width"] / 2) & (np.abs(x[:, 1] / x[:, 2] * K) < cams["height"] / 2)
        d = points - C; L = np.linalg.norm(d, axis=1); d = d / L[:, None]
        ok += inside & ((d * normals).sum(1) < -0.17) & (surf.first_hit(C, d) > L - 0.05)
    return ok >= 2


def score(result, truth, cams=None, holes=None, n=100000):
    np.random.seed(0)
    pt, ft = trimesh.sample.sample_surface(truth, n, seed=0)
    pr, _ = trimesh.sample.sample_surface(result, n, seed=1)
    pt, pr = np.asarray(pt), np.asarray(pr)
    tru, res = Surface(truth), Surface(result)
    st, sr = pt[:1500], pr[:1500]
    c0, c1 = result.bounds.mean(0), truth.bounds.mean(0)
    starts = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3)); R[range(3), perm] = sg
            if np.linalg.det(R) > 0:
                starts.append(R)
    # Also try turns about the vertical, since results stand upright but face any direction.
    for t in np.arange(0, 2 * np.pi, np.pi / 12):
        starts.append(np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]))
    def start(R):
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c1 - R @ c0
        return icp(sr, res, st, tru, M, 10)
    with ThreadPoolExecutor(4) as ex:
        tries = sorted(ex.map(start, starts), key=lambda x: x[1])
        tries = list(ex.map(lambda x: plane_icp(sr, res, st, tru, icp(sr, res, st, tru, x[0], 15)[0]), tries[:8]))
    M = min(tries, key=lambda x: x[1])[0]
    M, _ = plane_icp(pr[:20000], res, pt[:20000], tru, M)
    Ms, _ = plane_icp(pr[:20000], res, pt[:20000], tru, M, scale=True)

    def two_way(M):
        k = np.cbrt(np.linalg.det(M[:3, :3]))
        return tru.dist(apply(M, pr)), res.dist(apply(np.linalg.inv(M), pt)) * k
    st2 = lambda d: {"mean": round(float(d.mean()), 3), "p95": round(float(np.percentile(d, 95)), 3)}
    d1, d2 = two_way(M)
    s1, s2 = two_way(Ms)
    out = {"result_to_truth_mm": st2(d1), "truth_to_result_mm": st2(d2),
           "size_error_percent": round(float((1 / np.cbrt(np.linalg.det(Ms[:3, :3])) - 1) * 100), 3),
           "if_size_were_perfect": {"result_to_truth_mm": st2(s1), "truth_to_result_mm": st2(s2)},
           "closed": bool(result.is_watertight), "pieces": int(result.body_count),
           "through_holes": {"result": int((2 - result.euler_number) // 2), "truth": int((2 - truth.euler_number) // 2)},
           "volume_error_percent": round(float((result.volume / truth.volume - 1) * 100), 2) if result.is_watertight else None}
    if cams:
        v = seen(pt, truth.face_normals[ft], tru, cams)
        out["truth_visible_in_photos"] = round(float(v.mean()), 3)
        out["visible_truth_to_result_mm"] = st2(d2[v])
    if holes:
        Mi = np.linalg.inv(M); ok = []
        for h in holes:  # a straight line through the hole must pass without hitting the result
            p, d = np.array(h["point"], float), np.array(h["direction"], float)
            o = apply(Mi, p - 200 * d); e = Mi[:3, :3] @ d
            ok.append(bool(res.first_hit(o, e[None])[0] > 400))
        out["known_holes_open"] = ok
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("result"); a.add_argument("truth"); a.add_argument("--cameras"); a.add_argument("--holes"); a.add_argument("--json")
    a = a.parse_args()
    J = lambda p: json.loads(Path(p).read_text()) if p else None
    L = lambda p: trimesh.load(p, process=True)
    r = score(L(a.result), L(a.truth), J(a.cameras), J(a.holes))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
