"""Stage (after masks.py): reopen real holes that the outline step painted over.   python reopen.py WORK [--out FOLDER]

For every pixel inside an outline, work out what would be seen if the object were not there, and compare:
  - where the line of sight meets the table, other photos show what that spot of the table looks like;
  - elsewhere, the background colours of the same photo are used.
A patch is reopened only if it matches the background clearly better than the pixels around it do, and a patch in another
photo lies on the same line of sight. Reads cameras/ and masks/. Writes masks to --out (default: masks/, keeping the
originals in masks_before_reopen/) and reopen.json.
"""
import argparse, json, multiprocessing, shutil, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from common import load_cameras, table_plane

W = {}


def setup(work):
    cams = load_cameras(work); plane = (table_plane(np.load(work / "cameras/points.npy"), cams) or (None, None))[:2]
    W.update(cams=cams, plane=plane, names=list(cams))
    W["img"] = {k: ndimage.gaussian_filter(np.asarray(Image.open(work / "cameras/images" / k).convert("RGB"), np.float32), (0.7, 0.7, 0)) for k in cams}
    W["mask"] = {k: np.array(Image.open(work / f"masks/{Path(k).stem}.png").convert("L")) > 127 for k in cams}
    W["clear"] = {k: ~ndimage.binary_dilation(m, iterations=6) for k, m in W["mask"].items()}


def rays(c, uv):
    return np.hstack([(uv - c["K"][:2, 2]) / [c["K"][0, 0], c["K"][1, 1]], np.ones((len(uv), 1))]) @ c["R"]


def bilinear(img, uv):
    return np.stack([ndimage.map_coordinates(img[..., i], [uv[:, 1] - 0.5, uv[:, 0] - 0.5], order=1, mode="nearest") for i in range(3)], 1)


def mismatch(k, xs, ys):
    """Colour difference between each pixel and what the background behind it should look like. 255 = cannot tell."""
    c, img = W["cams"][k], W["img"][k]
    C = -c["R"].T @ c["t"]; d = rays(c, np.c_[xs + 0.5, ys + 0.5]); mine = img[ys, xs]
    err = np.full(len(ys), 255, np.float32)
    n, off = W["plane"]
    down = d @ n; s = np.where(down < -1e-6, -(C @ n + off) / np.minimum(down, -1e-6), np.inf)
    views = sorted((o for o in W["names"] if o != k), key=lambda o: np.linalg.norm(-W["cams"][o]["R"].T @ W["cams"][o]["t"] - C))
    X = C + d * np.where(np.isfinite(s), s, 0)[:, None]
    seen, cnt = np.full((len(ys), 5, 3), np.nan, np.float32), np.zeros(len(ys), int)
    for o in views:                                             # up to five photos that see this spot of the table
        todo = np.flatnonzero(np.isfinite(s) & (cnt < 5))
        if not len(todo):
            break
        q = W["cams"][o]; x = X[todo] @ q["R"].T + q["t"]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = x[:, :2] / x[:, 2:] * [q["K"][0, 0], q["K"][1, 1]] + q["K"][:2, 2]
        ok = (x[:, 2] > 0) & (uv[:, 0] > 1) & (uv[:, 1] > 1) & (uv[:, 0] < q["width"] - 1) & (uv[:, 1] < q["height"] - 1)
        ok[ok] = W["clear"][o][uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        t = todo[ok]; seen[t, cnt[t]] = bilinear(W["img"][o], uv[ok]); cnt[t] += 1
    on = cnt >= 3
    if on.any():
        med = np.nanmedian(seen[on], 1)
        spread = np.nanmedian(np.abs(seen[on] - med[:, None]).max(2), 1)       # other photos must agree with each other
        err[on] = np.where(spread < 22, np.abs(mine[on] - med).max(1), 255)
    if (~on).any():                                             # background away from the table: this photo's own colours
        gy, gx = np.nonzero(W["clear"][k][::6, ::6]); gy, gx = gy * 6, gx * 6
        e = rays(c, np.c_[gx + 0.5, gy + 0.5]) @ n
        far = (e >= -1e-6) | (-(C @ n + off) / np.minimum(e, -1e-6) > 0.9 * s[~on].min())
        if far.sum() > 50:
            pal = np.unique(np.round(img[gy[far], gx[far]] / 4), axis=0, return_counts=True)
            pal = pal[0][pal[1] > 0.02 * far.sum()] * 4            # only colours that cover a real share of the background
            if len(pal):
                err[~on] = np.min([np.abs(mine[~on] - q).max(1) for q in pal], 0)
    return err


def find(k, tol, min_px):
    m = W["mask"][k]
    ys, xs = np.nonzero(ndimage.binary_erosion(m, iterations=4))
    if not len(ys):
        return []
    err = mismatch(k, xs, ys)
    # This photo's own yardstick: how well the prediction works just outside the object, where the background is in plain view.
    near = W["clear"][k] & ndimage.binary_dilation(m[::4, ::4], iterations=25).repeat(4, 0).repeat(4, 1)[:m.shape[0], :m.shape[1]]
    gy, gx = np.nonzero(near); pick = np.random.default_rng(0).choice(len(gy), min(8000, len(gy)), replace=False)
    known = mismatch(k, gx[pick], gy[pick]); known = known[known < 255]
    if len(known) < 200:
        return []
    usual = float(np.percentile(known, 75)); tol = float(np.clip(3 * usual, 6, tol))
    E = np.full(m.shape, np.nan, np.float32); E[ys, xs] = err
    lab, cntr = ndimage.label(np.nan_to_num(E, nan=255) < tol)
    out = []
    for i, b in enumerate(ndimage.find_objects(lab), 1):
        b = tuple(slice(max(0, t.start - 6), t.stop + 6) for t in b); r = lab[b] == i
        if r.sum() < min_px:
            continue
        r = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(r, 2), iterations=1))[2:-2, 2:-2]
        core = ndimage.binary_opening(r, iterations=1)
        ring = ndimage.binary_dilation(r, iterations=5) & ~ndimage.binary_dilation(r, iterations=2)
        a, z = E[b][r], E[b][ring]; a, z = a[np.isfinite(a)], z[np.isfinite(z)]
        if core.sum() < min_px or not len(z) or np.median(z) < max(8 * usual, 5 * np.median(a)) or np.median(a) > min(1.5 * usual, 0.6 * tol):
            continue
        # Solid patches only: a speckle that happens to match the table is ragged.
        yy, xx = np.nonzero(core)
        yy, xx = yy + b[0].start, xx + b[1].start
        out.append(dict(photo=k, px=np.c_[xx, yy].astype(np.int32), err=float(np.median(a)), ring=float(np.median(z))))
    return out


def job(a):
    return find(*a)


def main():
    p = argparse.ArgumentParser(); p.add_argument("work", type=Path); p.add_argument("--out", type=Path)
    p.add_argument("--tol", type=float, default=22, help="upper limit for the colour difference (0-255) that counts as a match; each photo sets its own below this")
    p.add_argument("--min-px", type=int, default=9); p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args(); t0 = time.time(); setup(a.work)
    if W["plane"][0] is None:
        print(json.dumps({"reopened": 0, "note": "no table found"})); return
    # Workers share the photos already in memory; a copy each would need about 1.5 GB per worker.
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("fork")) as ex:
        found = sum(ex.map(job, [(k, a.tol, a.min_px) for k in W["names"]]), [])
    # Agreement: walk along the line of sight near the object, and look for a patch at that place in another photo.
    maps = {k: np.zeros(W["mask"][k].shape, bool) for k in W["names"]}
    for f in found:
        maps[f["photo"]][f["px"][:, 1], f["px"][:, 0]] = True
    n, off = W["plane"]; pts = []
    C = np.array([-c["R"].T @ c["t"] for c in W["cams"].values()])
    from common import focus_point
    mid = focus_point(W["cams"]); size = 0.6 * np.linalg.norm(C - mid, axis=1).mean()
    kept = []
    for f in found:
        c = W["cams"][f["photo"]]; o = -c["R"].T @ c["t"]; d = rays(c, f["px"].mean(0)[None] + 0.5)[0]
        t = np.linspace(((mid - o) @ d / (d @ d)) - size / np.linalg.norm(d), ((mid - o) @ d / (d @ d)) + size / np.linalg.norm(d), 600)
        X = o + d * t[:, None]; X = X[X @ n + off > 0.002 * size]; votes = np.zeros(len(X), int)
        for k in W["names"]:
            if k == f["photo"]:
                continue
            q = W["cams"][k]; x = X @ q["R"].T + q["t"]; uv = x[:, :2] / x[:, 2:] * [q["K"][0, 0], q["K"][1, 1]] + q["K"][:2, 2]
            ok = (x[:, 2] > 0) & (uv > 0).all(1) & (uv[:, 0] < q["width"]) & (uv[:, 1] < q["height"]); u = uv[ok].astype(int)
            hit = np.zeros(len(X), bool); hit[ok] = maps[k][u[:, 1], u[:, 0]]; votes += hit
        f["agree"] = int(votes.max()) if len(votes) else 0
        if f["agree"] >= 1:
            kept.append(f)
    out = a.out or a.work / "masks"
    if a.out is None and not (a.work / "masks_before_reopen").exists():
        shutil.copytree(a.work / "masks", a.work / "masks_before_reopen")
    out.mkdir(parents=True, exist_ok=True)
    for k in W["names"]:
        m = W["mask"][k].copy(); r = np.zeros_like(m)
        for f in kept:
            if f["photo"] == k:
                r[f["px"][:, 1], f["px"][:, 0]] = True
        m &= ~r
        Image.fromarray(m.astype(np.uint8) * 255).save(out / f"{Path(k).stem}.png")
    info = {"patches_found": len(found), "reopened": len(kept), "photos_changed": len({f["photo"] for f in kept}), "pixels": int(sum(len(f["px"]) for f in kept)), "seconds": round(time.time() - t0, 1)}
    (out.parent / f"{out.name}_reopen.json").write_text(json.dumps({**info, "patches": [{"photo": f["photo"], "pixels": len(f["px"]), "centre": f["px"].mean(0).round().tolist(), "match": round(f["err"], 1), "around": round(f["ring"], 1), "agree": f["agree"]} for f in kept]}, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
