"""Stage: measure distance at every pixel with PGSR. RESEARCH ONLY: PGSR's license bans commercial use.

Trains on the photos with the background blacked out, then saves PGSR's own distance maps. Its mesh export is not used
(it returns an empty mesh with Open3D 0.20.0), so PGSR and COLMAP share the same mesh stage and compare fairly.
Set PGSR_DIR to a built, patched copy: see colab/setup_pgsr.py.
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from common import focus_point, load_cameras, table_plane

EXPORT = '''
import sys, json, numpy as np, torch
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from gaussian_renderer import render, GaussianModel
p = ArgumentParser(); mp = ModelParams(p, sentinel=True); pp = PipelineParams(p); p.add_argument("--out"); p.add_argument("--iteration", default=-1, type=int)
a = get_combined_args(p); d = mp.extract(a); info = json.load(open(a.out + "/names.json"))
with torch.no_grad():
    g = GaussianModel(d.sh_degree); s = Scene(d, g, load_iteration=a.iteration, shuffle=False)
    bg = torch.zeros(3, device="cuda")
    for v in s.getTrainCameras():
        z = render(v, g, pp.extract(a), bg)["plane_depth"].squeeze()
        z = torch.where(torch.isfinite(z) & (z > 0) & (z < 50), z, torch.zeros_like(z)) / info["scale"]
        np.save(a.out + "/" + v.image_name + ".npy", z.cpu().numpy().astype(np.float32))
print("POINTS", len(g.get_xyz))
'''


def quat(R):
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    q = np.linalg.eigh(K)[1][[3, 0, 1, 2], -1]
    return q if q[0] >= 0 else -q


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("--iterations", type=int, default=30000)
    a = a.parse_args()
    t0, root = time.time(), Path(os.environ.get("PGSR_DIR", "/content/pgsr"))
    out, ds = a.work / "surface", a.work / "pgsr_data"
    shutil.rmtree(ds, ignore_errors=True); shutil.rmtree(a.work / "pgsr_model", ignore_errors=True)
    out.mkdir(exist_ok=True); (ds / "images").mkdir(parents=True); (ds / "sparse").mkdir()
    cams = load_cameras(a.work)
    f = focus_point(cams)
    # PGSR's settings assume a scene of a certain size, so put the object at 0 and the cameras 4 units away.
    k = 4 / np.mean([np.linalg.norm(-c["R"].T @ c["t"] - f) for c in cams.values()])
    lines, cl = [], []
    for i, (n, c) in enumerate(cams.items(), 1):
        s = Path(n).stem
        im, m = np.array(Image.open(a.work / "cameras/images" / n).convert("RGB")), np.array(Image.open(a.work / f"masks/{s}.png").convert("L")) > 127
        Image.fromarray(np.dstack([im * m[..., None], m.astype(np.uint8) * 255])).save(ds / f"images/{s}.png")
        t = k * (c["t"] + c["R"] @ f)
        cl.append(" ".join(map(str, [i, "PINHOLE", c["width"], c["height"], c["K"][0, 0], c["K"][1, 1], c["K"][0, 2], c["K"][1, 2]])))
        lines.append(" ".join(map(str, [i, *quat(c["R"]), *t, i, f"{s}.png"])) + "\n")
    (ds / "sparse/cameras.txt").write_text("\n".join(cl) + "\n"); (ds / "sparse/images.txt").write_text("\n".join(lines) + "\n")
    # Start from matched points on the object, topped up with random points in the space the outlines allow.
    p = np.load(a.work / "cameras/points.npy")
    rng = np.random.default_rng(0)
    p = np.concatenate([p, f + rng.uniform(-2 / k, 2 / k, (400000, 3))])
    hit, seen = np.zeros(len(p)), np.zeros(len(p))
    for n, c in cams.items():
        m = np.array(Image.open(a.work / f"masks/{Path(n).stem}.png").convert("L")) > 127
        x = p @ c["R"].T + c["t"]; uv = x @ c["K"].T
        u, v = (uv[:, :2] / uv[:, 2:]).T
        ok = (x[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < c["width"]) & (v < c["height"])
        seen += ok; hit[ok] += m[v[ok].astype(int), u[ok].astype(int)]
    p = p[(seen > 0) & (hit >= 0.9 * seen)]
    p = k * (p[rng.permutation(len(p))[:30000]] - f)
    (ds / "sparse/points3D.txt").write_text("\n".join(f"{i} {x} {y} {z} 128 128 128 0.5" for i, (x, y, z) in enumerate(p, 1)) + "\n")
    if len(p) < 500:
        raise SystemExit("Too few starting points inside the outlines.")
    model = a.work / "pgsr_model"
    it = a.iterations; q = it / 30000
    opt = {"iterations": it, "position_lr_max_steps": it, "densify_until_iter": int(15000 * q), "single_view_weight_from_iter": int(7000 * q),
           "multi_view_weight_from_iter": int(7000 * q), "multi_view_max_dis": 3.0, "save_iterations": it, "test_iterations": it}
    subprocess.run([sys.executable, "train.py", "-s", str(ds.resolve()), "-m", str(model.resolve()), "-r", "1", "--quiet",
                    *[x for o, v in opt.items() for x in (f"--{o}", str(v))]], cwd=root, check=True)
    (out / "names.json").write_text(json.dumps({"scale": k}))
    (root / "p3d_export.py").write_text(EXPORT)
    subprocess.run([sys.executable, "p3d_export.py", "-m", str(model.resolve()), "--out", str(out.resolve())], cwd=root, check=True)
    info = {"method": "pgsr", "iterations": it, "start_points": len(p), "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info)); print("\n" + json.dumps(info))


main()
