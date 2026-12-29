"""Were the right spots reopened? python bench/check_reopen.py SET BEFORE_MASKS AFTER_MASKS   Compares with outlines of the true shape."""
import json, sys
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
from scipy import ndimage
from score import Surface
R = Path(__file__).resolve().parents[1]; S = sys.argv[1]; obj = S.split("_")[0]; A, B = Path(sys.argv[2]), Path(sys.argv[3])
T = json.loads((R / f"data/bench/sets/{S}/true_cameras.json").read_text()); f = T["focal"]; s = Surface(trimesh.load(R / f"data/bench/truth/{obj}.ply"))
g = np.stack(np.meshgrid((np.arange(1600) - 799.5) / f, (np.arange(1200) - 599.5) / f), -1).reshape(-1, 2); g = np.hstack([g, np.ones((len(g), 1))])
hs = json.loads((R / "bench/holes_holes.json").read_text()) if obj == "holes" else []
good = bad = 0; see = {}
for n, c in T["cameras"].items():
    if not (B / f"{n[:-4]}.png").exists(): continue
    L = lambda p: np.array(Image.open(p / f"{n[:-4]}.png").convert("L").resize((1600, 1200), Image.NEAREST)) > 127
    a, b = L(A), L(B); re = a & ~b
    if not re.any() and not hs: continue
    C, Q = -np.array(c["R"]).T @ np.array(c["t"]), np.array(c["R"]); t = np.isfinite(s.first_hit(C, g @ Q)).reshape(1200, 1600)
    ok = ndimage.binary_dilation(~t, iterations=2)          # 2 pixels of leeway at edges
    good += int((re & ok).sum()); bad += int((re & ~ok).sum())
    lab, _ = ndimage.label(~t); big = np.bincount(lab.ravel())[1:].argmax() + 1
    for j, h in enumerate(hs):
        q = Q @ np.array(h["point"]) + np.array(c["t"]); u = q[:2] / q[2] * f + [800, 600]; r = h["width"] / 2 * f / q[2] + 2; yy, xx = np.ogrid[:1200, :1600]
        d = ((xx - u[0]) ** 2 + (yy - u[1]) ** 2 < r * r) & ~t & (lab != big)
        if d.sum() >= 9: see.setdefault(j, []).append((~a[d]).mean() > .5); see.setdefault((j, 1), []).append((~b[d]).mean() > .5)
print(S, "| reopened pixels: right", good, "wrong", bad)
for j, h in enumerate(hs):
    if j in see: print("  ", h["kind"], h["width"], "mm: shown in", len(see[j]), "photos | open before", int(sum(see[j])), "| after", int(sum(see[(j, 1)])))
