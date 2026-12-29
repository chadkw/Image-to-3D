"""Which measured points can be trusted: several photos must agree on them, and no outline or photo may contradict them."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage


def signed_px(mask):
    """Pixels from the outline: positive outside the object."""
    return ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)


def load_views(work, cams, surface, masks=None):
    """surface: folder of .npy distance maps, or an .npz holding them all."""
    z = np.load(surface) if str(surface).endswith(".npz") else None
    views = []
    for k, c in cams.items():
        s = Path(k).stem
        m = np.array(Image.open(Path(masks or Path(work) / "masks") / f"{s}.png").convert("L")) > 127
        d = z[s] if z is not None else np.load(Path(surface) / f"{s}.npy")
        inner = ndimage.binary_erosion(m, iterations=2)
        inner = np.array(Image.fromarray(inner).resize(d.shape[::-1], Image.NEAREST))
        views.append(dict(name=s, K=c["K"], R=c["R"], t=c["t"], C=-c["R"].T @ c["t"], w=c["width"], h=c["height"], mask=m,
                          sd=signed_px(m).astype(np.float32), d=np.where(inner, d, 0).astype(np.float32)))
    return views


def project(v, X):
    x = X @ v["R"].T + v["t"]
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = x[:, :2] / z[:, None] * [v["K"][0, 0], v["K"][1, 1]] + v["K"][:2, 2]
    return uv, z


def look(img, v, uv):
    """Nearest pixel of a map that covers the whole photo, possibly at a smaller size. NaN outside."""
    h, w = img.shape
    with np.errstate(invalid="ignore"):
        x, y = np.floor(uv[:, 0] * w / v["w"]), np.floor(uv[:, 1] * h / v["h"])
        ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    out = np.full(len(uv), np.nan, np.float32)
    out[ok] = img[y[ok].astype(int), x[ok].astype(int)]
    return out


def trusted_points(views, agree=3, tol=0.004, slack=2.0, stride=1):
    """Returns points, rough normals, index of the photo each came from, and how many other photos agree.

    tol is the allowed disagreement as a share of the distance to the camera. A point is dropped if it falls outside any
    outline by more than `slack` pixels, or if more photos see past it than agree with it.
    """
    P, N, I, A = [], [], [], []
    for i, v in enumerate(views):
        d = v["d"]; h, w = d.shape
        ys, xs = np.nonzero(d > 0)
        if stride > 1:
            k = (ys % stride == 0) & (xs % stride == 0); ys, xs = ys[k], xs[k]
        if not len(ys):
            continue
        z = d[ys, xs]
        u, q = (xs + 0.5) * v["w"] / w, (ys + 0.5) * v["h"] / h
        X = np.stack([(u - v["K"][0, 2]) / v["K"][0, 0] * z, (q - v["K"][1, 2]) / v["K"][1, 1] * z, z], 1)
        X = (X - v["t"]) @ v["R"]
        ok, n = np.ones(len(X), bool), np.zeros(len(X), int)
        past = np.zeros(len(X), int)
        for j, o in enumerate(views):
            uv, zz = project(o, X)
            sd = look(o["sd"], o, uv)
            ok &= ~((zz > 0) & (sd > slack))
            if j == i:
                continue
            dd = look(o["d"], o, uv)
            has = (zz > 0) & (dd > 0)
            n += has & (np.abs(dd - zz) < tol * zz)
            past += has & (dd - zz > 3 * tol * zz)
        ok &= (n >= agree) & (past < n)
        P.append(X[ok]); I.append(np.full(ok.sum(), i)); A.append(n[ok])
        N.append((v["C"] - X[ok]) / np.linalg.norm(v["C"] - X[ok], axis=1, keepdims=True))
    return np.concatenate(P), np.concatenate(N), np.concatenate(I), np.concatenate(A)
