"""Runs on the Colab machine (started by bench.py): set up, run the pipeline on each set, checkpoint after each stage."""
import json, os, subprocess, sys, tarfile, threading, time
from pathlib import Path

R = Path(__file__).resolve().parent
JOB, CP = json.loads((R / "job.json").read_text()), R / "env_colmap/bin/python"
STATE = {"checkpoints": {}, "done": False}
PACK = '''
import sys, numpy as np
from pathlib import Path
from PIL import Image
w = Path(sys.argv[1]); d = {}
for p in (w / "surface").glob("*.npy"):
    x = np.load(p); m = Image.open(w / f"masks/{p.stem}.png").resize(x.shape[::-1], Image.NEAREST)
    d[p.stem] = np.where(np.array(m) > 127, x, 0)
np.savez_compressed(w / "surface_masked.npz", **d)
'''


def save_state():
    t = R / "state.tmp"; t.write_text(json.dumps(STATE)); t.replace(R / "state.json")


def sh(c, env=None):
    print("$", c[:160], flush=True)
    return subprocess.run(c, shell=True, env={**os.environ, **(env or {})}).returncode


def checkpoint(w, s):
    rep = w / "run.json"
    if not rep.exists():
        return
    try:
        done = [k for k, v in json.loads(rep.read_text()).items() if v["ok"]]
    except json.JSONDecodeError:
        return
    if not done or STATE["checkpoints"].get(s) == ",".join(done):
        return
    if "surface" in done and not (w / "surface_masked.npz").exists():
        subprocess.run([sys.executable, R / "pack.py", w])
    t = R / f"{s}.tmp"
    with tarfile.open(t, "w:gz", compresslevel=1) as f:
        for n in ("run.json", "cameras", "masks", "surface/info.json", "surface_masked.npz", "mesh", "final", *[p.name for p in w.glob("*.log")]):
            if (w / n).exists():
                f.add(w / n, n, filter=lambda i: None if "_maps/" in i.name else i)  # skip COLMAP's huge scratch files
    t.replace(R / f"{s}.tgz")
    STATE["checkpoints"][s] = ",".join(done); save_state()


(R / "pack.py").write_text(PACK)
save_state()
sh(f"(uv venv -q --clear --python {sys.executable} {R}/env_colmap && uv pip install -q --python {CP} pycolmap-cuda12==4.2.1 numpy pillow) & "
   f"{sys.executable} -m pip install -q 'trimesh==4.*' scikit-image manifold3d==4.0.0 & wait")
env = {}
if JOB["pgsr"]:
    sh(f"{sys.executable} -m pip install -q plyfile")  # GPL, needed only by PGSR
    sh(f"{sys.executable} {R}/p3d/setup_pgsr.py {R}/pgsr")
    env["PGSR_DIR"] = str(R / "pgsr")
for s, h in JOB["sets"].items():
    w = R / "work" / s
    (w / "photos").mkdir(parents=True, exist_ok=True)
    if (R / f"{s}.tgz").exists():  # continue an earlier run
        with tarfile.open(R / f"{s}.tgz") as t:
            t.extractall(w, filter="data")
        z = w / "surface_masked.npz"
        if z.exists():
            sh(f"{sys.executable} -c \"import numpy as np; d = np.load('{z}'); [np.save('{w}/surface/' + k + '.npy', d[k]) for k in d.files]\"")
    sh(f"cp {R}/sets/{s}/photos/* {w}/photos/")
    print(f"##### {s}", flush=True)
    stop = threading.Event()
    def watch():
        while not stop.wait(5):
            checkpoint(w, s)
    th = threading.Thread(target=watch); th.start()
    sh(f"{sys.executable} {R}/p3d/run.py {w} --height-mm {h} --colmap-python {CP} {JOB['args']}", env)
    stop.set(); th.join(); checkpoint(w, s)
STATE["done"] = True; save_state()
print("##### ALL SETS DONE", flush=True)
