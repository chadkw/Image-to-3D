"""Redo the mesh and scale stages on this computer, from a run's saved distances. No GPU needed.

python bench/remesh.py outputs/RUN/SET outputs/NEW_RUN/SET --height-mm N [extra mesh.py options]
"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np

src, dst, h, extra = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[4], sys.argv[5:]
P3D = Path(__file__).resolve().parents[1] / "p3d"
dst.mkdir(parents=True, exist_ok=True); (dst / "surface").mkdir(exist_ok=True)
for d in ("cameras", "masks"):
    shutil.copytree(src / d, dst / d, dirs_exist_ok=True)
with np.load(src / "surface_masked.npz") as z:
    for k in z.files:
        np.save(dst / f"surface/{k}.npy", z[k])
rep = {k: v for k, v in json.loads((src / "run.json").read_text()).items() if k in ("cameras", "masks", "surface")}
for name, args in (("mesh", extra), ("scale", ["--height-mm", h])):
    r = subprocess.run([sys.executable, P3D / f"{name}.py", dst, *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-1500:])
    info = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1])
    rep[name] = {"ok": True, "seconds": info.get("seconds", 0), "peak_gpu_mb": 0, "info": info}
    print(json.dumps(info))
(dst / "run.json").write_text(json.dumps(rep, indent=1))
shutil.rmtree(dst / "surface")  # large, and still available in the source run
