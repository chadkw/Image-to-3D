"""Stage: measure distance at every pixel with COLMAP dense matching (needs an NVIDIA GPU). pycolmap and numpy only."""
import argparse, json, shutil, time
from pathlib import Path
import numpy as np, pycolmap
from PIL import Image


def read_map(path):
    with open(path, "rb") as f:
        head = b""
        while head.count(b"&") < 3:
            head += f.read(1)
        w, h, c = map(int, head.split(b"&")[:3])
        return np.fromfile(f, np.float32).reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


def crop_workspace(work, dst, margin=40):
    """Copy of COLMAP's workspace with every photo cropped to the object, so no time is spent on the table.

    Returns {name: (x, y, full width, full height, cropped width)}.
    """
    rec = pycolmap.Reconstruction(work / "cameras/sparse")
    shutil.rmtree(dst, ignore_errors=True)
    for d in ("images", "sparse", *[f"stereo/{x}" for x in ("depth_maps", "normal_maps", "consistency_graphs")]):
        (dst / d).mkdir(parents=True)
    cams, ims, tracks, box = [], [], {}, {}
    for i, im in sorted(rec.images.items()):
        m = np.array(Image.open(work / f"masks/{Path(im.name).stem}.png").convert("L")) > 127
        if not im.has_pose or not m.any():
            continue
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        x0, y0 = max(0, xs[0] - margin), max(0, ys[0] - margin)
        x1, y1 = min(m.shape[1], xs[-1] + 1 + margin), min(m.shape[0], ys[-1] + 1 + margin)
        box[im.name] = (int(x0), int(y0), m.shape[1], m.shape[0], int(x1 - x0))
        Image.open(work / "cameras/images" / im.name).convert("RGB").crop((x0, y0, x1, y1)).save(dst / "images" / im.name, quality=98)
        K = im.camera.calibration_matrix()
        cams.append(f"{i} PINHOLE {x1 - x0} {y1 - y0} {K[0, 0]} {K[1, 1]} {K[0, 2] - x0} {K[1, 2] - y0}")
        pts, n = [], 0
        for p in im.points2D:
            u, v = p.xy[0] - x0, p.xy[1] - y0
            if p.has_point3D() and 0 <= u < x1 - x0 and 0 <= v < y1 - y0:
                pts.append(f"{u} {v} {p.point3D_id}"); tracks.setdefault(p.point3D_id, []).append(f"{i} {n}"); n += 1
        x, y, z, w = im.cam_from_world().rotation.quat
        t = im.cam_from_world().translation
        ims.append(f"{i} {w} {x} {y} {z} {t[0]} {t[1]} {t[2]} {i} {im.name}\n" + " ".join(pts))
    (dst / "sparse/cameras.txt").write_text("\n".join(cams) + "\n")
    (dst / "sparse/images.txt").write_text("\n".join(ims) + "\n")
    with open(dst / "sparse/points3D.txt", "w") as f:
        for k, tr in tracks.items():
            if len(tr) >= 2:
                f.write(f"{k} {' '.join(map(str, rec.points3D[k].xyz))} 128 128 128 1 {' '.join(tr)}\n")
    keep = {k for k, tr in tracks.items() if len(tr) >= 2}
    if len(keep) < len(tracks):  # points left in a single photo after cropping: unlink them
        L = (dst / "sparse/images.txt").read_text().split("\n")
        for j in range(1, len(L), 2):
            e = L[j].split()
            L[j] = " ".join(x for a in range(0, len(e), 3) for x in (e[a], e[a + 1], e[a + 2] if int(e[a + 2]) in keep else "-1"))
        (dst / "sparse/images.txt").write_text("\n".join(L))
    (dst / "stereo/patch-match.cfg").write_text("".join(f"{n}\n__auto__, 20\n" for n in box))
    (dst / "stereo/fusion.cfg").write_text("".join(f"{n}\n" for n in box))
    return box


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("--max-size", type=int, default=1100, help="longest side of the cropped photos; larger is slower")
    a.add_argument("--window", type=int, default=5)
    a.add_argument("--no-crop", action="store_true", help="also measure the table and background (slower)")
    a = a.parse_args()
    t0, cam = time.time(), a.work / "cameras"
    o = pycolmap.PatchMatchOptions()
    o.max_image_size, o.window_radius, o.cache_size = a.max_size, a.window, 5.0
    ws, box = cam, None
    if not a.no_crop:
        ws = a.work / "surface_tmp"; box = crop_workspace(a.work, ws)
    pycolmap.patch_match_stereo(ws, options=o)
    out = a.work / "surface"; out.mkdir(exist_ok=True)
    cover, skipped = [], []
    for n in json.loads((cam / "cameras.json").read_text())["images"]:
        if box is not None and n not in box:
            continue
        f = ws / f"stereo/depth_maps/{n}.geometric.bin"
        if not f.exists():  # COLMAP skips a photo that shares too few points with the others
            skipped.append(n)
            w, h = Image.open(cam / "images" / n).size
            np.save(out / (Path(n).stem + ".npy"), np.zeros((h, w), np.float32)); cover.append(0.0)
            continue
        d = read_map(f)
        if box is not None:  # put the crop back in its place in the full photo
            x, y, w, h, cw = box[n]
            q = d.shape[1] / cw  # below 1 when COLMAP shrank a large crop to max-size: keep the whole map at that scale
            x, y, w, h = (int(round(v * q)) for v in (x, y, w, h))
            full = np.zeros((h + 2, w + 2), np.float32); full[y:y + d.shape[0], x:x + d.shape[1]] = d; d = full[:h, :w]
        np.save(out / (Path(n).stem + ".npy"), np.where(d > 0, d, 0).astype(np.float32))
        cover.append(float((d > 0).mean()))
    if len(skipped) > len(cover) / 3:
        raise SystemExit(f"COLMAP could not measure {len(skipped)} of {len(cover)} photos. Check the outlines first.")
    info = {"method": "colmap", "photos_not_measured": skipped, "max_size": a.max_size, "window": a.window, "cropped": box is not None, "pixels_measured": round(float(np.mean(cover)), 3),
            "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info)); print(json.dumps(info))


main()
