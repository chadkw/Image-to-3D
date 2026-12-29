"""Stage: find where each photo was taken from, using COLMAP. Needs only pycolmap and numpy.

--features aliked   ALIKED + LightGlue (licenses allow commercial use)
--features sift     classic SIFT on the processor (allows commercial use); --siftgpu uses SiftGPU, which does NOT
"""
import argparse, json, os, shutil, time
from pathlib import Path
import numpy as np, pycolmap


def strangers(rec, max_angle=25, least=0.05, min_points=30):
    """Photo pairs placed side by side that share almost no points.

    Real neighbours see the same spots. When an object looks alike on two sides, photos of both sides get placed on one
    side, and then neighbours turn up that have next to nothing in common. Returns (such pairs, neighbour pairs checked).
    """
    seen = {}
    for im in rec.images.values():
        if im.has_pose:
            P = im.cam_from_world().matrix()
            seen[im.name] = (-P[:, :3].T @ P[:, 3], np.unique([p.point3D_id for p in im.points2D if p.has_point3D()]))
    if not rec.points3D:
        return [], 0
    middle = np.median([p.xyz for p in rec.points3D.values()], 0)
    names, bad, checked = sorted(n for n in seen if len(seen[n][1]) >= min_points), [], 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            u, v = seen[a][0] - middle, seen[b][0] - middle
            if np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))) < max_angle:
                checked += 1
                if len(np.intersect1d(seen[a][1], seen[b][1])) < least * min(len(seen[a][1]), len(seen[b][1])):
                    bad.append([a, b])
    return bad, checked


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("--features", choices=["aliked", "sift"], default="sift")
    a.add_argument("--max-points", type=int, default=4096, help="points per photo; matching time grows with its square")
    a.add_argument("--thorough", action="store_true", help="slower, but places more photos when they are small, few or low in texture")
    a.add_argument("--siftgpu", action="store_true", help="find points on the GPU: its license BANS commercial use")
    a = a.parse_args()
    t0, out, tmp = time.time(), a.work / "cameras", a.work / "cameras_tmp"
    for d in (out, tmp):
        shutil.rmtree(d, ignore_errors=True)
    tmp.mkdir(parents=True)
    photos, db = a.work / "photos", tmp / "db.db"
    ex, ma = pycolmap.FeatureExtractionOptions(), pycolmap.FeatureMatchingOptions()
    if a.features == "aliked":
        ex.type = pycolmap.FeatureExtractorType.ALIKED_N16ROT
        ma.type = pycolmap.FeatureMatcherType.ALIKED_LIGHTGLUE
    ex.sift.max_num_features = a.max_points
    if a.thorough:  # copes far better with surfaces seen at a slant
        ex.sift.estimate_affine_shape = ex.sift.domain_size_pooling = ma.guided_matching = True
    dev = pycolmap.Device.auto if a.siftgpu else pycolmap.Device.cpu
    if not a.siftgpu:  # every thread keeps its own large copy of a photo, so too many of them fill the memory
        ex.num_threads = min(os.cpu_count() or 1, 6)
    pycolmap.extract_features(db, photos, camera_mode=pycolmap.CameraMode.SINGLE, extraction_options=ex, device=dev)
    pycolmap.match_exhaustive(db, matching_options=ma, device=dev)
    recs = pycolmap.incremental_mapping(db, photos, tmp)
    if not recs:
        raise SystemExit("No cameras found. The photos may lack texture or overlap.")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    best = tmp / "best"; best.mkdir(); rec.write(best)
    pycolmap.undistort_images(out, best, photos)  # also makes the folders COLMAP's dense matching needs
    rec = pycolmap.Reconstruction(out / "sparse")
    images = {}
    for im in rec.images.values():
        if im.has_pose:
            P, cam = im.cam_from_world().matrix(), im.camera
            images[im.name] = {"K": cam.calibration_matrix().tolist(), "R": P[:, :3].tolist(), "t": P[:, 3].tolist(),
                               "width": cam.width, "height": cam.height}
    pts = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 3 and p.error < 2])
    np.save(out / "points.npy", pts)
    total = [p.name for p in sorted(photos.iterdir())]
    bad, checked = strangers(rec)
    if bad:
        print("WARNING: some photos were placed side by side but show different things. Two sides that look alike were probably merged.")
    info = {"features": a.features, "siftgpu": a.siftgpu, "thorough": a.thorough, "photos": len(total), "found": len(images), "missing": [n for n in total if n not in images],
            "separate_groups": len(recs), "points": len(pts), "reprojection_px": round(rec.compute_mean_reprojection_error(), 3),
            "sides_may_be_merged": bool(bad), "neighbours_with_nothing_in_common": len(bad), "neighbours_checked": checked, "examples": bad[:5],
            "seconds": round(time.time() - t0, 1)}
    (out / "cameras.json").write_text(json.dumps({"info": info, "images": images}))
    print(json.dumps(info))


main()
