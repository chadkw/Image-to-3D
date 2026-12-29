"""Check the scorer on copies of the mug with known damage. python bench/test_score.py"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, trimesh
from score import score

ROOT = Path(__file__).resolve().parents[1]
truth = trimesh.load(ROOT / "data/bench/truth/mug.ply")
holes = json.loads((ROOT / "bench/holes_mug.json").read_text())
turn = trimesh.transformations.rotation_matrix(2.0, [0.1, 0.2, 1]); turn[:3, 3] = [30, -12, 5]


def moved(f):
    m = truth.copy(); m = f(m) or m; m.apply_transform(turn); return m


def grow(m):  # push the surface out by exactly 0.5 mm along flat areas
    m = m.subdivide_to_size(3); m.vertices += 0.5 * m.vertex_normals; return m


def bigger(m): m.apply_scale(1.02)
def plugged(m): return trimesh.boolean.union([m, trimesh.creation.box((14, 6, 40), trimesh.transformations.translation_matrix(holes[0]["point"]))], engine="manifold")
def torn(m): return trimesh.Trimesh(m.vertices, m.faces[50:])


cases = dict(copy=lambda m: None, grow=grow, bigger=bigger, plugged=plugged, torn=torn)
with ThreadPoolExecutor(5) as ex:
    r = dict(zip(cases, ex.map(lambda f: score(moved(f), truth, holes=holes, n=15000), cases.values())))
mean = lambda k: r[k]["result_to_truth_mm"]["mean"]
checks = {
    "perfect copy scores ~0": mean("copy") < 0.01 and r["copy"]["truth_to_result_mm"]["p95"] < 0.02,
    "perfect copy: closed, handle open": r["copy"]["closed"] and r["copy"]["known_holes_open"] == [True] and abs(r["copy"]["size_error_percent"]) < 0.02,
    "0.5 mm growth scores ~0.5": 0.42 < mean("grow") < 0.55,
    "2% oversize is reported as 2%": abs(r["bigger"]["size_error_percent"] - 2) < 0.05 and r["bigger"]["if_size_were_perfect"]["result_to_truth_mm"]["mean"] < 0.01,
    "plugged handle is caught": r["plugged"]["known_holes_open"] == [False] and r["plugged"]["closed"],
    "torn mesh is not closed": not r["torn"]["closed"],
}
for k, v in checks.items():
    print("PASS" if v else "FAIL", k)
if not all(checks.values()):
    print(json.dumps(r, indent=1)); raise SystemExit(1)
