"""Stage: put the photos' colors on the finished mesh.

Every spot is colored from the few photos that see it best: straight on, close, in focus of the outline and not hidden.
Photos are first evened out for brightness and white balance. Glare is played down by comparing each photo with what most
others show at the same spot. Spots no photo saw get the color of their surroundings and are counted in the report.

Writes  final/object.glb  sharp color as a picture wrapped around the mesh
        final/object.ply  closed mesh with one color per point
Shape and size stay exactly as the scale stage made them.
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import gmres
from trimesh.transformations import rotation_matrix
from common import load_cameras


def project(c, X):
    x = X @ c["R"].T + c["t"]
    uv = x @ c["K"].T
    return uv[:, :2] / uv[:, 2:], x[:, 2]


def rasterize(uv, z, faces, w, h):
    """Distance map and nearest triangle for every pixel (pixel centres at whole numbers). -1 = nothing there."""
    depth, near = np.full(w * h, np.inf), np.full(w * h, -1)
    t, tz = uv[faces], z[faces]
    lo = np.ceil(np.maximum(t.min(1), 0)).astype(int)
    hi = np.floor(np.minimum(t.max(1), [w - 1, h - 1])).astype(int)
    size = (hi - lo).max(1) + 1
    ok = (tz.min(1) > 0) & (hi >= lo).all(1)
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok &= np.abs(det) > 1e-9
    s0 = 0
    for s in [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128, 512, 4096]:
        ids = np.flatnonzero(ok & (size > s0) & (size <= s)); s0 = s
        gy, gx = np.mgrid[:s, :s]; g = np.stack([gx.ravel(), gy.ravel()], 1)
        step = max(1, 4_000_000 // len(g))
        for k in range(0, len(ids), step):
            f = ids[k:k + step]
            p = lo[f][:, None] + g[None]
            d = p - t[f, 0][:, None]
            b1 = (d[..., 0] * e2[f, 1][:, None] - d[..., 1] * e2[f, 0][:, None]) / det[f][:, None]
            b2 = (e1[f, 0][:, None] * d[..., 1] - e1[f, 1][:, None] * d[..., 0]) / det[f][:, None]
            m = (b1 >= -1e-6) & (b2 >= -1e-6) & (b1 + b2 <= 1 + 1e-6) & (p <= hi[f][:, None]).all(-1)
            i, j = np.nonzero(m)
            b1, b2, f, p = b1[i, j], b2[i, j], f[i], p[i, j]
            q = 1 / ((1 - b1 - b2) / tz[f, 0] + b1 / tz[f, 1] + b2 / tz[f, 2])
            pix = p[:, 1] * w + p[:, 0]
            order = np.argsort(-q, kind="stable")  # nearest is written last, so it wins
            pix, q, f = pix[order], q[order], f[order]
            np.minimum.at(depth, pix, q)
            best = q <= depth[pix]
            near[pix[best]] = f[best]
    return depth.reshape(h, w), near.reshape(h, w)


def sample(img, uv):
    """Color between pixels, bilinear. img is h x w x 3 floats."""
    h, w = img.shape[:2]
    x, y = np.clip(uv[:, 0], 0, w - 1.001), np.clip(uv[:, 1], 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, b = (x - i)[:, None].astype(np.float32), (y - j)[:, None].astype(np.float32)
    return (img[j, i] * (1 - a) + img[j, i + 1] * a) * (1 - b) + (img[j + 1, i] * (1 - a) + img[j + 1, i + 1] * a) * b


def refine(m, max_faces):
    """Split large triangles, without changing the shape, so that color can vary inside them."""
    from manifold3d import Manifold, Mesh
    if len(m.faces) >= max_faces:
        return m
    length = np.sqrt(m.area / max_faces / 0.35)
    for _ in range(8):
        s = Manifold(Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))).refine_to_length(float(length)).to_mesh()
        if len(s.tri_verts) <= 1.15 * max_faces:
            break
        length *= 1.2
    r = trimesh.Trimesh(np.asarray(s.vert_properties)[:, :3], np.asarray(s.tri_verts), process=False)
    if not len(r.faces) or r.is_watertight != m.is_watertight or abs(r.volume / m.volume - 1) > 1e-3:
        print("warning: could not split large triangles, using the mesh as it is")
        return m
    return r


def neighbours(m):
    e = m.edges_unique
    n = len(m.vertices)
    A = sparse.coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    A = A + A.T
    return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)).astype(np.float32) @ A


def weigh_photos(work, cams, m, spread):
    """For every mesh point and photo: how much to trust the photo there, and the color it shows."""
    V, N, F = np.asarray(m.vertices), m.vertex_normals, m.faces
    W, C = np.zeros((len(cams), len(V)), np.float32), np.zeros((len(cams), len(V), 3), np.float32)
    pixel = [np.nan] * len(cams)

    def one(job):
        i, (k, c) = job
        w, h = c["width"], c["height"]
        uv, z = project(c, V)
        depth, _ = rasterize(uv, z, F, w, h)
        mask = np.asarray(Image.open(work / "masks" / (Path(k).stem + ".png"))) > 127
        tol = 0.006 * spread
        finite = np.where(np.isfinite(depth), depth, 1e6)
        jump = ndimage.maximum_filter(finite, 3) - ndimage.minimum_filter(finite, 3) > 3 * tol
        inside = np.pad(mask & np.isfinite(depth) & ~jump, 1)      # stay clear of outlines, where colors mix
        margin = ndimage.distance_transform_edt(inside)[1:-1, 1:-1]
        p = np.round(uv).astype(int)
        ok = (z > 0) & (p >= 0).all(1) & (p[:, 0] < w) & (p[:, 1] < h)
        j = np.flatnonzero(ok)
        j = j[z[j] < depth[p[j, 1], p[j, 0]] + tol]
        centre = -c["R"].T @ c["t"]
        look = centre - V[j]
        cos = (look * N[j]).sum(1) / np.linalg.norm(look, axis=1)
        fine = c["K"][0, 0] / z[j]
        W[i, j] = np.clip((cos - 0.2) / 0.8, 0, 1) ** 2 * fine ** 2 * np.clip((margin[p[j, 1], p[j, 0]] - 1.5) / 6, 0, 1)
        img = np.asarray(Image.open(work / "cameras/images" / k).convert("RGB"), np.float32) / 255
        C[i, j] = sample(img, uv[j])
        if len(j):
            pixel[i] = np.median(1 / fine)

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(one, enumerate(cams.items())))
    return W / max(W.max(), 1e-12), C, float(np.nanmedian(pixel))


def typical(W, C):
    """What most photos show at each point: the median over photos that see it."""
    X = np.where((W > 0.02)[..., None], C, np.nan)
    seen = (W > 0.02).any(0)
    out = np.zeros(C.shape[1:], np.float32)
    out[seen] = np.nanmedian(X[:, seen], 0)
    return out, seen


def even_out(W, C):
    """Brightness and white balance of each photo relative to the others, one number per color channel."""
    g = np.ones((len(W), 3), np.float32)
    for _ in range(6):
        ref, seen = typical(W, C / g[:, None])
        for i in range(len(W)):
            use = (W[i] > 0.05) & seen & (ref.min(1) > 0.06) & (C[i].max(1) < 0.97)
            if use.sum() > 200:
                g[i] = np.median(C[i][use] / ref[use], 0)
        g /= np.exp(np.log(g).mean(0))
    return g


def fill_unseen(m, col, seen, A):
    """Spread color smoothly from seen points into unseen ones."""
    if seen.all() or not seen.any():
        return col
    u = np.flatnonzero(~seen)
    L = sparse.identity(len(u), format="csr", dtype=np.float64) - A[u][:, u]
    mean, out = col[seen].mean(0), col.copy()
    for ch in range(3):
        b = A[u][:, np.flatnonzero(seen)] @ (col[seen, ch] - mean[ch])
        x, _ = gmres(L + 1e-6 * sparse.identity(len(u)), b, rtol=1e-4, maxiter=60, restart=30)
        out[u, ch] = np.clip(x + mean[ch], 0, 1)
    return out


def paint(work, max_faces=120_000, photos_per_spot=3, max_picture=4096, skip=()):
    cams = {k: c for k, c in load_cameras(work).items() if k not in skip}
    m = trimesh.load(work / "mesh/mesh.ply", process=False)
    spread = float(np.linalg.norm(m.extents))
    m = refine(m, max_faces)
    A = neighbours(m)
    W, C, pixel = weigh_photos(work, cams, m, spread)
    gain = even_out(W, C)
    C /= gain[:, None]
    ref, seen = typical(W, C)
    light = np.array([0.299, 0.587, 0.114], np.float32)
    glare = 0.0
    for i in range(len(W)):
        use = W[i] > 0
        off = np.where(use & seen, (C[i] - ref) @ light, 0)
        for _ in range(3):                       # judge patches, not single points, so fine detail is not mistaken for glare
            off = 0.5 * off + 0.5 * (A @ off)
        keep = np.exp(-(np.clip(off - 0.04, 0, None) / 0.07) ** 2 - (np.clip(-off - 0.06, 0, None) / 0.15) ** 2)
        glare += float((use & (keep < 0.5)).sum())
        W[i] *= keep
    glare /= max(int((W > 0).sum()), 1)
    if len(W) > photos_per_spot:                 # weights fade to zero, so there is no visible border between photos
        W = np.clip(W - np.partition(W, -photos_per_spot - 1, axis=0)[-photos_per_spot - 1], 0, None)
    total = W.sum(0)
    seen = total > 1e-6
    col = np.zeros((len(m.vertices), 3), np.float32)
    col[seen] = np.einsum("iv,ivc->vc", W, C)[seen] / total[seen, None]
    del C
    col = fill_unseen(m, col, seen, A)

    # The picture: two triangles share one small square. Each has a border of its own color, so nothing bleeds across.
    F = m.faces
    side = int(np.ceil(np.sqrt(np.ceil(len(F) / 2))))
    n = int(np.clip(np.ceil(np.percentile(m.edges_unique_length, 90) / pixel) + 3, 5, max(5, max_picture // side)))
    j, i = np.mgrid[:n, :n]; i, j = i.ravel(), j.ravel()
    first = i + j <= n - 1
    s = n - 3
    square, second = np.arange(len(F)) // 2, np.arange(len(F)) % 2 == 1
    ox, oy = square % side * n, square // side * n
    pic, sumw = np.zeros((side * n, side * n, 3), np.float32), np.zeros((side * n, side * n), np.float32)
    parts = []
    for flip in (False, True):
        ii, jj = (i[~first], j[~first]) if flip else (i[first], j[first])
        b1, b2 = ((n - 1 - ii) / s, (n - 1 - jj) / s) if flip else (ii / s, jj / s)
        parts.append((np.flatnonzero(second == flip), ii, jj, np.stack([1 - b1 - b2, b1, b2], 1).astype(np.float32)))
    V = np.asarray(m.vertices, np.float32)

    def blocks():
        for ids, ii, jj, B in parts:
            for q in range(0, len(ids), 40_000):
                f = ids[q:q + 40_000]
                yield f, B, (oy[f][:, None] + jj).ravel(), (ox[f][:, None] + ii).ravel()

    for f, B, y, x in blocks():
        pic[y, x] = np.einsum("tk,fkc->ftc", B, col[F[f]]).reshape(-1, 3) * 1e-4
        sumw[y, x] = 1e-4
    for v, (k, c) in enumerate(cams.items()):
        img = np.asarray(Image.open(work / "cameras/images" / k).convert("RGB"), np.float32) / 255 / gain[v]
        any_w = W[v][F].max(1) > 0
        for f, B, y, x in blocks():
            u = any_w[f]
            if not u.any():
                continue
            u_t = np.repeat(u, len(B)); y, x, f = y[u_t], x[u_t], f[u]
            w = np.clip(np.einsum("tk,fk->ft", B, W[v][F[f]]).ravel(), 0, None)
            X = np.einsum("tk,fkc->ftc", B, V[F[f]]).reshape(-1, 3)
            pic[y, x] += sample(img, project(c, X)[0]) * w[:, None]; sumw[y, x] += w
    pic = np.clip(pic / np.maximum(sumw, 1e-9)[..., None], 0, 1)
    corner = np.array([[0, 0], [s, 0], [0, s]]) + 0.5
    uv = np.where(second[:, None, None], n - corner, corner) + np.stack([ox, oy], 1)[:, None]
    uv = uv / (side * n)
    uv[..., 1] = 1 - uv[..., 1]
    area = m.area_faces
    info = {"photos_used": len(cams), "color_guessed_share_of_area": round(float(area[~seen[F].all(1)].sum() / area.sum()), 3),
            "brightness_range_between_photos": [round(float(gain.mean(1).min()), 2), round(float(gain.mean(1).max()), 2)],
            "glare_or_odd_share_played_down": round(glare, 3), "picture_px": side * n, "triangles": len(F)}
    return {"mesh": m, "vertex_colors": col, "seen": seen, "picture": pic, "uv": uv, "info": info}


def to_final(work):
    """The move, turn and resize that the scale stage applied, read from its own output."""
    a = np.asarray(trimesh.load(work / "mesh/mesh.ply", process=False).vertices)
    b = np.asarray(trimesh.load(work / "final/object_measured.ply", process=False).vertices)
    if a.shape != b.shape:
        raise SystemExit("final/ does not belong to mesh/. Run the scale stage again.")
    T = trimesh.registration.procrustes(a, b, reflection=False)[0]
    err = np.abs(trimesh.transform_points(a, T) - b).max()
    if err > 1e-3 * np.ptp(b, 0).max():
        raise SystemExit("final/ does not match mesh/. Run the scale stage again.")
    return T


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("--max-faces", type=int, default=120_000)
    a.add_argument("--photos-per-spot", type=int, default=3, help="fewer is sharper, more is smoother")
    a = a.parse_args()
    t0 = time.time()
    T = to_final(a.work)
    r = paint(a.work, a.max_faces, a.photos_per_spot)
    out, m = a.work / "final", r["mesh"]
    m.apply_transform(T)
    byte = lambda x: np.round(x * 255).astype(np.uint8)
    p = trimesh.Trimesh(m.vertices, m.faces, process=False)
    p.visual = trimesh.visual.ColorVisuals(p, vertex_colors=np.c_[byte(r["vertex_colors"]), np.full(len(m.vertices), 255, np.uint8)])
    p.export(out / "object.ply")
    g = trimesh.Trimesh(m.vertices[m.faces].reshape(-1, 3), np.arange(3 * len(m.faces)).reshape(-1, 3), process=False,
                        vertex_normals=m.vertex_normals[m.faces].reshape(-1, 3))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(byte(r["picture"])), metallicFactor=0.0, roughnessFactor=0.6)
    g.visual = trimesh.visual.TextureVisuals(uv=r["uv"].reshape(-1, 2), material=mat)
    g.apply_scale(0.001); g.apply_transform(rotation_matrix(-np.pi / 2, [1, 0, 0]))

    def plain_lookup(tree):  # no shrunken copies of the picture: they would mix neighbouring triangles
        tree["samplers"] = [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}]
        for t in tree["textures"]:
            t["sampler"] = 0
    (out / "object.glb").write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(g), include_normals=True, tree_postprocessor=plain_lookup))
    rep = json.loads((out / "report.json").read_text())
    rep["closed"] = bool(trimesh.load(out / "object.ply").is_watertight)
    rep["colour"] = "from the photos; see object_measured.ply for measured (grey) and filled-in (orange) areas"
    rep["colour_guessed_share_of_area"] = r["info"]["color_guessed_share_of_area"]
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    info = {**r["info"], "closed": rep["closed"], "glb_mb": round((out / "object.glb").stat().st_size / 1e6, 1), "seconds": round(time.time() - t0, 1)}
    (out / "color.json").write_text(json.dumps(info)); print(json.dumps(info))


if __name__ == "__main__":
    main()
