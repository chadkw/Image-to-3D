"""Build photo_to_3d.ipynb from the scripts in p3d/, so the notebook works on its own.   python colab/make_notebook.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["common", "photos", "cameras", "masks", "surface_colmap", "mesh", "scale", "color", "run", "checkpoint"]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)})


def code(s, title):
    cells.append({"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
                  "source": (f"#@title {title}\n" + s.strip()).splitlines(True)})


md("""
# Photos to a 3D model

Turns photos of **one solid, matte object** into a closed 3D mesh at its real size, in color. Takes about 40 to 50 minutes for 60 photos.

1. Menu: **Runtime > Change runtime type > T4 GPU > Save**.
2. Fill in the settings below, then choose **Runtime > Run all**.
3. If asked, allow access to Google Drive. Then pick your photos when the upload button appears.

**For good photos:** stand the object on a patterned surface such as newspaper. Take about 60 sharp photos all the way
around, at low, middle and high angles, plus a few from almost straight above. Keep the zoom the same and the object still.
Plain, shiny or see-through objects need temporary texture, such as matte scanning spray.
""")
code('''
NAME = "my_object"  #@param {type:"string"}
#@markdown Measure one of these on the real object, in millimetres:
MEASURED = "height above the table"  #@param ["height above the table", "longest straight length"]
MILLIMETRES = 100.0  #@param {type:"number"}
#@markdown Saving to Drive lets you continue after a lost connection. Run all again with the same name to pick up where it stopped.
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
#@markdown Leave empty to upload photos from your computer, or give a folder, such as /content/drive/MyDrive/mug_photos
PHOTO_FOLDER = ""  #@param {type:"string"}
#@markdown Tick this to throw away earlier progress for this name.
START_OVER = False  #@param {type:"boolean"}
#@markdown If two sides look alike, photos can end up on the wrong side. The notebook then stops. Tick this to continue anyway.
IGNORE_SIDE_WARNING = False  #@param {type:"boolean"}

import re
from pathlib import Path
NAME = re.sub(r"[^A-Za-z0-9_-]+", "_", NAME.strip()).strip("_") or "my_object"
assert MILLIMETRES > 0, "Enter the measurement in millimetres."
WORK, SAVE = Path("/content/p3d_work") / NAME, None
if SAVE_TO_DRIVE or PHOTO_FOLDER.startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
if SAVE_TO_DRIVE:
    SAVE = Path("/content/drive/MyDrive/photo_to_3d") / NAME
print("Ready:", NAME)
''', "1. Settings")
files = {f"{n}.py": (ROOT / f"p3d/{n}.py").read_text() for n in STAGES}
code('''
import json, os, subprocess, sys
from pathlib import Path
if subprocess.run("nvidia-smi", capture_output=True).returncode:
    raise RuntimeError("No GPU. Choose Runtime > Change runtime type > T4 GPU, then Run all again.")
FILES = ''' + repr(files) + '''
P3D, ENV = Path("/content/p3d"), Path("/content/env_colmap")
P3D.mkdir(exist_ok=True)
for n, text in FILES.items():
    (P3D / n).write_text(text)
CP = ENV / "bin/python"  # COLMAP needs its own environment, because Colab's PyTorch uses a newer CUDA
jobs = [f"uv venv -q --clear --python {sys.executable} {ENV} && uv pip install -q --python {CP} pycolmap-cuda12==4.2.1 numpy==2.4.6 pillow==13.0.0",
        f"{sys.executable} -m pip install -q trimesh==4.12.2 scikit-image==0.25.2 manifold3d==4.0.0 transformers==5.24.1 pillow-heif"]
for j, p in [(j, subprocess.Popen(j, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for j in jobs]:
    log = p.communicate()[0]
    if p.returncode:
        raise RuntimeError("Install failed:\\n" + log[-2000:])
print("Tools installed")
''', "2. Install the tools (1 to 2 minutes)")
code('''
import shutil
CHECKPOINT = SAVE / "progress.tgz" if SAVE else None
def tool(*c):
    r = subprocess.run([sys.executable, *map(str, c)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError((r.stderr.strip() or r.stdout.strip()).splitlines()[-1])
    return r.stdout
if START_OVER:
    shutil.rmtree(WORK, ignore_errors=True)
    if CHECKPOINT and CHECKPOINT.exists():
        CHECKPOINT.unlink()
if not (WORK / "photos.json").exists() and CHECKPOINT and CHECKPOINT.exists():
    tool(P3D / "checkpoint.py", "load", WORK, CHECKPOINT); print("Continuing from the progress saved in Drive")
if not (WORK / "photos.json").exists():
    if PHOTO_FOLDER:
        src = Path(PHOTO_FOLDER)
        assert src.is_dir(), f"No such folder: {src}"
    else:
        from google.colab import files as colab_files
        src = Path("/content/p3d_upload"); shutil.rmtree(src, ignore_errors=True); src.mkdir()
        print("Choose all your photos at once:")
        here = os.getcwd(); os.chdir(src)
        try:
            colab_files.upload()
        finally:
            os.chdir(here)
    print(tool(P3D / "photos.py", WORK, src))
    if CHECKPOINT:
        tool(P3D / "checkpoint.py", "save", WORK, CHECKPOINT)
print(len(list((WORK / "photos").iterdir())), "photos ready")
''', "3. Add your photos")
code('''
size = ["--height-mm" if MEASURED.startswith("height") else "--longest-mm", str(MILLIMETRES)]
LABEL = {"cameras": "Finding where each photo was taken (10 to 15 min)", "masks": "Outlining the object (2 min)",
         "surface": "Measuring the surface (20 to 30 min)", "mesh": "Building the mesh (1 min)", "scale": "Setting the real size", "color": "Adding the color (2 to 3 min)"}
for stage, label in LABEL.items():
    rep = WORK / "run.json"
    before = json.loads(rep.read_text()) if rep.exists() else {}
    print(label, flush=True)
    # The size is always set again, so a corrected measurement takes effect.
    redo = ["--redo", "scale"] if stage == "scale" else []
    r = subprocess.run([sys.executable, str(P3D / "run.py"), str(WORK), *size, "--colmap-python", str(CP), "--until", stage, *redo], capture_output=True, text=True)
    now = json.loads(rep.read_text()) if rep.exists() else {}
    if r.returncode:
        log = WORK / f"{stage}.log"
        lines = [l for l in (log.read_text(errors="replace") if log.exists() else r.stderr).splitlines() if l.strip()]
        raise RuntimeError(f"This step failed: {lines[-1] if lines else 'no message'}\\nFull log: {log}")
    if CHECKPOINT and now != before:
        tool(P3D / "checkpoint.py", "save", WORK, CHECKPOINT)
    if stage == "cameras" and now["cameras"]["info"].get("sides_may_be_merged") and not IGNORE_SIDE_WARNING:
        raise RuntimeError("Some photos were placed side by side but show different things. Two sides of the object that look alike were "
                           "probably merged, which gives a wrong shape. Put newspaper under the object and take the photos again, with "
                           "START_OVER ticked. To continue anyway, tick IGNORE_SIDE_WARNING in step 1 and run all again.")
print("Finished")
''', "4. Make the 3D model")
code('''
info, rep = json.loads((WORK / "run.json").read_text()), json.loads((WORK / "final/report.json").read_text())
cam, mask, mesh = info["cameras"]["info"], info["masks"]["info"], info["mesh"]["info"]
print(f"Size: {' x '.join(f'{v:.1f}' for v in rep['size_mm'])} mm, volume {rep['volume_cm3']} cm3")
print("Closed mesh:", "yes" if rep["closed"] else "NO", "| holes through the object:", mesh["through_holes"])
print(f"Photos used: {cam['found']} of {cam['photos']} | filled in, not measured: {100 * mesh['filled_share_of_area']:.0f}% of the surface (orange in the lower pictures)")
print(f"Color guessed from the surroundings: {100 * rep['colour_guessed_share_of_area']:.0f}% of the surface")
warn = []
if cam.get("sides_may_be_merged"):
    warn.append("Two sides that look alike were probably merged, so the shape may be wrong.")
if cam["found"] < 0.9 * cam["photos"]:
    warn.append(f"{len(cam['missing'])} photos could not be placed. Use a more patterned surface and more overlap.")
if mask.get("reaches_table") is False:
    warn.append("The outlines stop above the table, so part of the object is probably missing.")
if mesh["too_plain"]:
    warn.append("The surface is too plain to measure well, so hollows and flat faces are guesses. Add temporary texture and take the photos again.")
if mesh["photos_cutting_off_object"]:
    warn.append(f"The object is cut off at the edge of {mesh['photos_cutting_off_object']} photos.")
if not rep["closed"]:
    warn.append("The mesh is not closed.")
print("\\n".join("WARNING: " + w for w in warn) or "No warnings")
print("The inside of a closed object cannot be seen in photos, so it is treated as solid.")
import numpy as np, trimesh, matplotlib.pyplot as plt
fig = plt.figure(figsize=(15, 10))
for row, name in enumerate(("object.ply", "object_measured.ply")):
    m = trimesh.load(WORK / "final" / name)
    p, f = trimesh.sample.sample_surface(m, 60000, seed=0)
    shade = 1 if row == 0 else (0.45 + 0.55 * np.abs(m.face_normals[f] @ [0.4, -0.6, 0.7]))[:, None]
    col = m.visual.vertex_colors[m.faces[f][:, 0], :3] / 255 * shade
    for i, (el, az) in enumerate([(20, -60), (20, 120), (75, -60)]):
        ax = fig.add_subplot(2, 3, 3 * row + i + 1, projection="3d"); ax.scatter(*p.T, c=col, s=1.5, linewidths=0); ax.view_init(el, az)
        ax.set_box_aspect(np.ptp(p, 0)); ax.set_axis_off()
plt.show()
''', "5. Check the result")
code('''
out = Path("/content") / f"{NAME}_3d.zip"
import zipfile
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for n in ("object.glb", "object.ply", "object_measured.ply", "report.json"):
        z.write(WORK / "final" / n, f"{NAME}/{n}")
if SAVE:
    for n in ("object.glb", "object.ply", "object_measured.ply", "report.json"):
        shutil.copy(WORK / "final" / n, SAVE / n)
    print("Also saved in Drive:", SAVE)
from google.colab import files as colab_files
colab_files.download(str(out))
''', "6. Download the model")
md("""
**Your files:** `object.glb` has the sharpest color and is best for viewing. It is in metres with y up, as that format requires. `object.ply` is one closed mesh in millimetres with z up, best for simulation. `object_measured.ply` is the same shape, with orange marking surface that was filled in rather than measured.

**Main tools:** COLMAP (BSD, with SiftGPU switched off because its license bans commercial use), SAM 2.1 (Apache 2.0), trimesh and scikit-image (MIT and BSD), Manifold (Apache 2.0).
""")
nb = {"cells": [{**c, "id": f"c{i}"} for i, c in enumerate(cells)], "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
(ROOT / "colab/photo_to_3d.ipynb").write_text(json.dumps(nb, indent=1))
print("Wrote colab/photo_to_3d.ipynb")
