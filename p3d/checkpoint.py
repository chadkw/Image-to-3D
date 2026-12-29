"""Save a work folder to one file after a stage, and bring it back in a new session.

python p3d/checkpoint.py save WORK FILE.tgz
python p3d/checkpoint.py load WORK FILE.tgz
"""
import shutil, sys, tarfile
from pathlib import Path
import numpy as np
from PIL import Image

PARTS = ("photos", "photos.json", "run.json", "cameras", "masks", "surface/info.json", "surface_masked.npz", "mesh", "final")


def save(w, dst):
    if (w / "surface/info.json").exists():  # keep distances on the object only, which is far smaller
        d = {}
        for p in (w / "surface").glob("*.npy"):
            x = np.load(p); m = np.array(Image.open(w / f"masks/{p.stem}.png").convert("L").resize(x.shape[::-1], Image.NEAREST))
            d[p.stem] = np.where(m > 127, x, 0)
        np.savez_compressed(w / "surface_masked.npz", **d)
    tmp = w.parent / (dst.name + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as t:
        for n in (*PARTS, *[p.name for p in w.glob("*.log")]):
            if (w / n).exists():
                t.add(w / n, n, filter=lambda i: None if "_maps/" in i.name or "_graphs/" in i.name else i)
    side = dst.with_name(dst.name + ".part")  # a cut-off copy must never replace a good one
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(tmp, side); side.replace(dst); tmp.unlink()


def load(w, src):
    w.mkdir(parents=True, exist_ok=True)
    with tarfile.open(src) as t:
        t.extractall(w, filter="data")
    if (w / "surface_masked.npz").exists():
        with np.load(w / "surface_masked.npz") as z:
            for k in z.files:
                np.save(w / f"surface/{k}.npy", z[k])


if __name__ == "__main__":
    {"save": save, "load": load}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
