"""Run the notebook's own cells on a fresh Colab machine and fetch the result.

python colab/test_notebook.py PHOTO_FOLDER HEIGHT_MM OUT_FOLDER [--upscale 3000]

Differences from a real user: photos come from a folder instead of the upload button, a plain folder stands in for Drive,
and the browser download is skipped. After the outlines are done the work folder is deleted to test resuming.
"""
import argparse, io, json, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
from PIL import Image

ROOT, S = Path(__file__).resolve().parents[1], "p3d-notebook"


def colab(*c, timeout=900):
    r = subprocess.run(["colab", *map(str, c)], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def cell(td, src, name, limit=1500):
    f = Path(td) / "cell.py"
    f.write_text(src + f"\nprint('@@OK {name}')\n")
    t = time.time(); code, out = colab("exec", "-s", S, "-f", f, "--timeout", limit, timeout=7200)
    ok = f"@@OK {name}" in out
    print(f"--- {name}: {'ok' if ok else 'FAILED'} in {time.time() - t:.0f} s\n{out[-1800:]}", flush=True)
    if not ok:
        raise SystemExit(f"Cell failed: {name}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("photos", type=Path); a.add_argument("height"); a.add_argument("out", type=Path); a.add_argument("--upscale", type=int, default=0)
    a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    nb = json.loads((ROOT / "colab/photo_to_3d.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for old, new in (('MILLIMETRES = 100.0', f'MILLIMETRES = {a.height}'), ('SAVE_TO_DRIVE = True', 'SAVE_TO_DRIVE = False'),
                     ('PHOTO_FOLDER = ""', 'PHOTO_FOLDER = "/content/test_photos"'), ('NAME = "my_object"', 'NAME = "notebook test"')):
        assert src[0].count(old) == 1, old
        src[0] = src[0].replace(old, new)
    src[0] += '\nSAVE = Path("/content/stand_in_drive") / NAME'
    src[5] = src[5].replace("colab_files.download(str(out))", "print('zip', out.stat().st_size)")
    for i in range(20):
        code, msg = colab("new", "-s", S, "--gpu", "T4")
        if not code:
            break
        time.sleep(30)
    else:
        raise SystemExit("No machine: " + msg[-300:])
    try:
        with tempfile.TemporaryDirectory() as td:
            tar = Path(td) / "photos.tgz"
            with tarfile.open(tar, "w") as t:
                for p in sorted(a.photos.iterdir()):
                    im = Image.open(p)
                    if a.upscale:
                        im = im.resize((a.upscale, round(a.upscale * im.height / im.width)), Image.LANCZOS)
                    b = io.BytesIO(); im.save(b, "JPEG", quality=92); i = tarfile.TarInfo(p.name); i.size = b.tell(); b.seek(0); t.addfile(i, b)
            data = tar.read_bytes(); n = 0
            for n, k in enumerate(range(0, len(data), 25 * 2**20)):
                part = Path(td) / f"photos.{n:03d}"; part.write_bytes(data[k:k + 25 * 2**20])
                if not any(not colab("upload", "-s", S, part, f"/content/{part.name}")[0] for _ in range(4)):
                    raise SystemExit("Upload failed")
            print(f"uploaded {len(data) / 1e6:.0f} MB", flush=True)
            cell(td, "import subprocess\nsubprocess.run('mkdir -p /content/test_photos && cat /content/photos.0* | tar x -C /content/test_photos', shell=True, check=True)", "unpack test photos")
            for k, name in enumerate(("settings", "install", "photos")):
                cell(td, src[k], name)
            cell(td, src[3].replace('"surface": "Measuring the surface (20 to 30 min)", "mesh": "Building the mesh (1 min)", "scale": "Setting the real size", "color": "Adding the color (2 to 3 min)"', ""), "first two stages")
            cell(td, "shutil.rmtree(WORK)", "pretend the machine was lost")
            cell(td, src[2], "photos again: must continue from saved progress")
            for k, name in ((3, "make the model"), (4, "check the result"), (5, "download")):
                cell(td, src[k], name, 3600)
            for f in ("final/object.ply", "final/object.glb", "final/object_measured.ply", "final/report.json", "run.json", "mesh/filled.npy"):
                (a.out / f).parent.mkdir(parents=True, exist_ok=True)
                print(f, colab("download", "-s", S, f"/content/p3d_work/notebook_test/{f}", a.out / f)[0])
    finally:
        print(colab("stop", "-s", S)[1].strip()[-100:], colab("sessions")[1].strip()[-120:], colab("usage")[1][:60])


main()
