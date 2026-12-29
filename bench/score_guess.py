"""Score AI-guessed shapes against the truth: python bench/score_guess.py GUESS.ply TRUTH.ply --height-mm 95

A guess has no real size and stands along y. It is turned upright and sized by its height, as a user would do it,
then scored like any other result. Writes GUESS_score.json next to the guess.
"""
import argparse, json
from pathlib import Path
import numpy as np, open3d as o3d, trimesh
import score as S


def load(path, height, faces=150000):
    m = trimesh.load(path, process=True)
    parts = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    n = np.bincount(parts); m.update_faces(parts == n.argmax()); m.remove_unreferenced_vertices()  # drop floating specks
    lost = 1 - n.max() / n.sum()
    if len(m.faces) > faces:
        o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
        o = o.simplify_quadric_decimation(faces); m = trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles))
    v = m.vertices[:, [0, 2, 1]] * [1, -1, 1]  # y up -> z up
    if height:
        v = v * height / np.ptp(v[:, 2])
    m.vertices = v - [*((v.min(0) + v.max(0)) / 2)[:2], v[:, 2].min()]
    return m, lost


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("guess", type=Path); p.add_argument("truth"); p.add_argument("--height-mm", type=float, required=True)
    a = p.parse_args()
    g, lost = load(a.guess, a.height_mm); t = trimesh.load(a.truth, process=True)
    r = S.score(g, t, n=40000)
    r["extents_mm"] = {"guess": g.extents.round(1).tolist(), "truth": t.extents.round(1).tolist()}; r["specks_dropped"] = round(float(lost), 4)
    a.guess.with_name(a.guess.stem + "_score.json").write_text(json.dumps(r, indent=1))
    print(a.guess.stem, "| mean", r["result_to_truth_mm"]["mean"], "/", r["truth_to_result_mm"]["mean"], "| p95", r["result_to_truth_mm"]["p95"], "/", r["truth_to_result_mm"]["p95"],
          "| best-size mean", r["if_size_were_perfect"]["truth_to_result_mm"]["mean"], "| closed", r["closed"], "| holes", r["through_holes"], "| volume %", r["volume_error_percent"], "| extents", r["extents_mm"])
