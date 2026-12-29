"""Score the color stage: color the mesh without some photos, then check how well it predicts those photos.

python bench/score_color.py WORK [--every 6] [--disturb] [--max-faces N] [--picture OUT.png]
--disturb first gives every photo its own brightness, tint and a bright glare spot; the hidden photos stay clean.
Differences are in color steps of 0-255, over the object's pixels that the mesh covers. WORK is not changed.
"""
import argparse, json, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p3d"))
from color import paint, project, rasterize, sample
from common import load_cameras


def disturb(work, tmp, hidden):
    (tmp / "cameras/images").mkdir(parents=True)
    for n in ("masks", "mesh"):
        (tmp / n).symlink_to((work / n).resolve())
    (tmp / "cameras/cameras.json").symlink_to((work / "cameras/cameras.json").resolve())
    rng = np.random.default_rng(3)
    for k, c in load_cameras(work).items():
        img = np.asarray(Image.open(work / "cameras/images" / k).convert("RGB"), np.float32)
        if k not in hidden:
            img = img * np.exp(rng.normal(0, 0.15) + rng.normal(0, 0.05, 3))
            m = np.asarray(Image.open(work / "masks" / (Path(k).stem + ".png"))) > 127
            y, x = np.nonzero(m); q = rng.integers(len(y))
            gy, gx = np.mgrid[:img.shape[0], :img.shape[1]]
            img = img + 200 * np.exp(-((gx - x[q]) ** 2 + (gy - y[q]) ** 2) / (2 * (0.06 * np.sqrt(m.sum())) ** 2))[..., None]
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(tmp / "cameras/images" / k, format="PNG")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("--every", type=int, default=6); a.add_argument("--disturb", action="store_true")
    a.add_argument("--max-faces", type=int, default=120_000); a.add_argument("--photos-per-spot", type=int, default=3)
    a.add_argument("--picture", type=Path)
    a = a.parse_args()
    t0, cams = time.time(), load_cameras(a.work)
    hidden = list(cams)[a.every // 2::a.every]
    with tempfile.TemporaryDirectory() as d:
        src = a.work
        if a.disturb:
            src = Path(d) / "w"; disturb(a.work, src, hidden)
        r = paint(src, a.max_faces, a.photos_per_spot, skip=hidden)
    m, pic, size = r["mesh"], r["picture"], len(r["picture"])
    uv_px = np.stack([r["uv"][..., 0], 1 - r["uv"][..., 1]], -1) * size - 0.5
    seen, rows, tiles = r["seen"][m.faces].all(1), [], []
    for k in hidden:
        c = cams[k]; w, h = c["width"], c["height"]
        uv, z = project(c, np.asarray(m.vertices))
        _, face = rasterize(uv, z, m.faces, w, h)
        mask = np.asarray(Image.open(a.work / "masks" / (Path(k).stem + ".png"))) > 127
        y, x = np.nonzero((face >= 0) & ndimage.binary_erosion(mask, iterations=3))
        f = face[y, x]; t, tz = uv[m.faces[f]], z[m.faces[f]]
        e1, e2, q = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], np.stack([x, y], 1) - t[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        b = np.stack([(q[:, 0] * e2[:, 1] - q[:, 1] * e2[:, 0]) / det, (e1[:, 0] * q[:, 1] - e1[:, 1] * q[:, 0]) / det], 1)
        b = np.c_[1 - b.sum(1), b] / tz; b /= b.sum(1, keepdims=True)
        shown = sample(pic, np.einsum("nk,nkc->nc", b, uv_px[f])) * 255
        dots = np.einsum("nk,nkc->nc", b, r["vertex_colors"][m.faces[f]]) * 255
        true = np.asarray(Image.open(a.work / "cameras/images" / k).convert("RGB"), np.float32)[y, x]
        s = seen[f]
        rows.append([np.abs(shown - true)[s].mean(), np.abs(dots - true)[s].mean(), np.abs(true - np.median(true, 0))[s].mean(),
                     np.abs((shown - true)[s].mean(0)).mean(), (~s).mean()])
        if len(tiles) < 3:
            im = np.full((h, 2 * w, 3), 255, np.uint8); im[y, x] = true; im[y, x + w] = np.clip(shown, 0, 255)
            tiles.append(im[y.min():y.max() + 1, np.r_[x.min():x.max() + 1, w + x.min():w + x.max() + 1]])
    v = np.mean(rows, 0)
    print(json.dumps({"hidden_photos": len(hidden), "disturbed": a.disturb, "error_picture": round(float(v[0]), 2), "error_ply_points": round(float(v[1]), 2),
                      "error_if_one_flat_color": round(float(v[2]), 2), "overall_tint": round(float(v[3]), 2),
                      "guessed_share_of_pixels": round(float(v[4]), 3), **r["info"], "seconds": round(time.time() - t0, 1)}))
    if a.picture:
        H, Wd = sum(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
        im, y = np.full((H, Wd, 3), 255, np.uint8), 0
        for t in tiles:
            im[y:y + t.shape[0], :t.shape[1]] = t; y += t.shape[0]
        Image.fromarray(im).save(a.picture)


main()
