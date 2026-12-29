"""Runs on Colab: set up, then run the pipeline on each uploaded test set and pack the results."""
import json, os, subprocess, sys, time
from pathlib import Path

R = Path("/content/p3d_bench"); JOB = json.loads((R / "job.json").read_text())
CP = R / "env_colmap/bin/python"


def sh(c):
    print("$", c[:150], flush=True)
    p = subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for l in p.stdout:
        print(l.rstrip()[:1500], flush=True)
    return p.wait()


t = time.time()
if not CP.exists():
    sh(f"uv venv -q --python {sys.executable} {R}/env_colmap && uv pip install -q --python {CP} pycolmap-cuda12==4.2.1 numpy & {sys.executable} -m pip install -q trimesh==4.* scikit-image & wait")
print("setup seconds", round(time.time() - t))
for s, height in JOB["sets"].items():
    w = R / "work" / JOB["tag"] / s
    (w / "photos").mkdir(parents=True, exist_ok=True)
    sh(f"cp -n {R}/sets/{s}/photos/* {w}/photos/")
    print(f"##### {s}", flush=True)
    sh(f"{sys.executable} {R}/p3d/run.py {w} --height-mm {height} --colmap-python {CP} {JOB['args']}")
    # Keep distances inside the outlines only: small enough to download, enough to redo the mesh stage elsewhere.
    (R / "pack.py").write_text('''
import sys, numpy as np
from pathlib import Path
from PIL import Image
w = Path(sys.argv[1]); d = {}
for p in (w / "surface").glob("*.npy"):
    x = np.load(p); m = Image.open(w / f"masks/{p.stem}.png").resize(x.shape[::-1], Image.NEAREST)
    d[p.stem] = np.where(np.array(m) > 127, x, 0)
np.savez_compressed(w / "surface_masked.npz", **d)
''')
    sh(f"{sys.executable} {R}/pack.py {w}; cd {w} && tar czf {R}/{s}.tgz --ignore-failed-read *.log run.json final mesh masks cameras/cameras.json cameras/points.npy surface/info.json surface_masked.npz; ls -la {R}/{s}.tgz")
print("ALL SETS DONE")
