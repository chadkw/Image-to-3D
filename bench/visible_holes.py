"""Which real holes can the photos show? python bench/visible_holes.py SET [--object holes]
From the true shape and cameras: for each through hole, how many pixels of each photo look right through it at something
that is not the object. PASS MARK, fixed before the hole check was written: a hole is "clearly visible" when at least two
photos have 9 or more such pixels. Only for scoring: the pipeline never reads this.
"""
import json, sys
from pathlib import Path
import numpy as np, trimesh
from score import Surface
ROOT = Path(__file__).resolve().parents[1]


def visible(obj, cams, holes, sub=2):
    s, out = Surface(obj), []
    K = np.array([[cams["focal"], 0, cams["width"] / 2], [0, cams["focal"], cams["height"] / 2], [0, 0, 1]])
    for h in holes:
        if not h.get("through", True):
            continue
        p, d, r = np.array(h["point"]), np.array(h["direction"]) / np.linalg.norm(h["direction"]), h["width"] / 2
        px = []
        for c in cams["cameras"].values():
            R, t = np.array(c["R"]), np.array(c["t"]); C = -R.T @ t
            q = R @ p + t; uv = (K @ q)[:2] / q[2]; a = r * cams["focal"] / q[2] + 2
            g = np.stack(np.meshgrid(*[np.arange(np.floor(x - a), np.ceil(x + a), 1 / sub) + 0.5 / sub for x in uv]), -1).reshape(-1, 2)
            e = np.hstack([(g - K[:2, 2]) / cams["focal"], np.ones((len(g), 1))]) @ R
            den = e @ d
            with np.errstate(divide="ignore", invalid="ignore"):
                x = C + e * (((p - C) @ d) / den)[:, None]     # where the ray crosses the hole's middle
            inside = np.linalg.norm(x - p, axis=1) < r
            px.append(int((inside & ~np.isfinite(s.first_hit(C, e))).sum() / sub ** 2))
        px = np.sort(px)[::-1]
        out.append({**h, "photos_showing_it": int((px >= 9).sum()), "best_pixels": px[:3].tolist(), "clearly_visible": bool((px >= 9).sum() >= 2)})
    return out


if __name__ == "__main__":
    S = sys.argv[1]; o = S.split("_")[0]
    hs = json.loads((ROOT / ("data/bench/truth/holes_list.json" if o == "holes" else f"bench/holes_{o}.json")).read_text())
    for h in hs: h.setdefault("width", 25.0); h.setdefault("kind", "handle")
    r = visible(trimesh.load(ROOT / f"data/bench/truth/{o}.ply"), json.loads((ROOT / f"data/bench/sets/{S}/true_cameras.json").read_text()), hs)
    (ROOT / f"data/bench/sets/{S}/visible_holes.json").write_text(json.dumps(r, indent=1))
    for h in r: print(h["kind"], h["width"], "mm | photos showing it", h["photos_showing_it"], "| most pixels", h["best_pixels"], "| clearly visible", h["clearly_visible"])
