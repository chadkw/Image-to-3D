"""Stage: find where each photo was taken from, using COLMAP. Needs only pycolmap and numpy.

--features aliked   ALIKED + LightGlue (licenses allow commercial use)
--features sift     classic SIFT on the processor (allows commercial use); --siftgpu uses SiftGPU, which does NOT
"""
import argparse, json, os, shutil, time
from pathlib import Path
import numpy as np, pycolmap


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
    info = {"features": a.features, "siftgpu": a.siftgpu, "thorough": a.thorough, "photos": len(total), "found": len(images), "missing": [n for n in total if n not in images],
            "separate_groups": len(recs), "points": len(pts), "reprojection_px": round(rec.compute_mean_reprojection_error(), 3),
            "seconds": round(time.time() - t0, 1)}
    (out / "cameras.json").write_text(json.dumps({"info": info, "images": images}))
    print(json.dumps(info))


main()
