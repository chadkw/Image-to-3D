"""Shared helpers: load the camera file and find the table plane."""
import json
from pathlib import Path
import numpy as np


def load_cameras(work):
    d = json.loads((Path(work) / "cameras/cameras.json").read_text())["images"]
    return {n: {**c, "K": np.array(c["K"]), "R": np.array(c["R"]), "t": np.array(c["t"])} for n, c in sorted(d.items())}


def focus_point(cams):
    """Point closest to all the cameras' central viewing lines: roughly the middle of the object."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cams.values():
        d, C = c["R"][2], -c["R"].T @ c["t"]
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ C
    return np.linalg.solve(A, b)


def table_plane(points, cams, seed=0):
    """Largest flat surface among the matched points. Returns (n, d, share); height above table = n.x + d.

    None if no plane holds at least 25% of the nearby points and lowest_plane() finds nothing either.
    """
    C = np.array([-c["R"].T @ c["t"] for c in cams.values()])
    f = focus_point(cams)
    dist = np.linalg.norm(C - f, axis=1).mean()
    p = points[np.linalg.norm(points - f, axis=1) < dist]
    if len(p) < 50:
        return None
    rng, tol, best = np.random.default_rng(seed), dist * 0.003, None
    for _ in range(2000):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((p - a) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(5):  # refine on the inliers
        m = p[best].mean(0)
        n = np.linalg.svd(p[best] - m, full_matrices=False)[2][2]
        best = np.abs((p - m) @ n) < tol
    if best.mean() < 0.25:
        return lowest_plane(p, C, f, dist * 0.006, seed)
    if ((C - m) @ n).mean() < 0:
        n = -n
    return n, float(-n @ m), float(best.mean())


def lowest_plane(p, C, f, tol, seed=0, share=0.10, below=0.06):
    """The table when it has few points: a flat patch with every camera above it and almost nothing below it.

    p: points near the object, C: camera positions, f: middle of the object, which must be above the table too. A few
    points may lie below: a floor beside a mat, or false matches. Flat sides of the object fail these tests.
    """
    rng, best, most = np.random.default_rng(seed), None, max(20, share * len(p))
    for _ in range(6000):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if ((C - a) @ n).mean() < 0:
            n = -n
        h = (p - a) @ n
        on = np.abs(h) < tol
        if on.sum() > most and ((C - a) @ n).min() > 5 * tol and (f - a) @ n > 5 * tol and (h < -3 * tol).mean() < below:
            best, most = on, on.sum()
    if best is None:
        return None
    for _ in range(5):
        m = p[best].mean(0)
        n = np.linalg.svd(p[best] - m, full_matrices=False)[2][2]
        if ((C - m) @ n).mean() < 0:
            n = -n
        h = (p - m) @ n
        best = np.abs(h) < tol
    if best.sum() < 20 or (h < -3 * tol).mean() >= below or ((C - m) @ n).min() <= 0 or (f - m) @ n <= 0:
        return None
    return n, float(-n @ m), float(best.mean())
