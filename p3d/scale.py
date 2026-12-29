"""Stage: give the mesh its real size from one measurement, and save it standing upright in mm.

--height-mm   height of the object above the table (default choice)
--longest-mm  longest straight-line size, for when no table was found
"""
import argparse, json
from pathlib import Path
import numpy as np, trimesh
from trimesh.transformations import rotation_matrix


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--height-mm", type=float); g.add_argument("--longest-mm", type=float)
    a = a.parse_args()
    m = trimesh.load(a.work / "mesh/mesh.ply", process=False)
    filled = np.load(a.work / "mesh/filled.npy")
    table = json.loads((a.work / "mesh/table.json").read_text())
    if table:
        n = np.array(table["normal"])
        m.apply_translation(n * table["offset"])
        m.apply_transform(trimesh.geometry.align_vectors(n, [0, 0, 1]))
    if a.height_mm:
        if not table:
            raise SystemExit("No table was found, so height is unknown. Use --longest-mm instead.")
        # Filled-in tops bulge above the real one, so use measured points for the top when there are some close to it.
        z, top_from = m.vertices[:, 2], "whole mesh"
        top = z.max()
        near = z[~filled & (z > 0.94 * top)]
        if len(near) >= 50:
            top, top_from = np.percentile(near, 99), "measured points"
        s = a.height_mm / top
    else:
        h = m.convex_hull.vertices
        top_from = None
        s = a.longest_mm / max(np.linalg.norm(h - p, axis=1).max() for p in h)
    m.apply_scale(s)
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    out = a.work / "final"; out.mkdir(exist_ok=True)
    (out / "color.json").unlink(missing_ok=True)  # colors of an earlier size are out of date
    # Orange marks surface that was filled in, not measured.
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.where(filled[:, None], [230, 120, 30, 255], [190, 190, 190, 255]).astype(np.uint8))
    m.export(out / "object_measured.ply")  # kept as it is; the color stage replaces the two files below
    m.export(out / "object.ply")
    g = m.copy(); g.apply_scale(0.001); g.apply_transform(rotation_matrix(-np.pi / 2, [1, 0, 0]))  # GLB standard: metres, y up
    g.export(out / "object.glb")
    m = trimesh.load(out / "object.ply")  # check the saved file, not the copy in memory
    rep = {"measurement_given_mm": a.height_mm or a.longest_mm, "height_mm": round(float(m.extents[2]), 2), "height_set_from": top_from, "size_mm": m.extents.round(2).tolist(), "volume_cm3": round(float(m.volume) / 1000, 2),
           "closed": bool(m.is_watertight), "units": {"ply": "mm, z up", "glb": "metres, y up"}, "colour": "orange = filled in, grey = measured"}
    (out / "report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep))


main()
