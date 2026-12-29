"""Score every finished run under outputs/ and write outputs/results.md. python bench/score_all.py"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import trimesh
from score import score

ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads(p.read_text()) if p.exists() else None


def one(run):
    s, f = run.name, run / "final/object.ply"
    out, obj = run / "score.json", s.split("_")[0]
    if not f.exists():
        return
    if not out.exists() or out.stat().st_mtime < max(f.stat().st_mtime, (ROOT / "bench/score.py").stat().st_mtime):
        r = score(trimesh.load(f), trimesh.load(ROOT / f"data/bench/truth/{obj}.ply"), J(ROOT / f"data/bench/sets/{s}/true_cameras.json"),
                  J(ROOT / f"bench/holes_{obj}.json"))
        out.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    runs = sorted(p.parent for p in (ROOT / "outputs").glob("*/*/run.json"))
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(one, runs))
    L = ["| Run | Object | Result to truth, mean / 95% (mm) | Truth to result, mean / 95% (mm) | Same, photographed areas only | Size error | Closed | Holes (got / true) | Handle open | Filled in | Minutes | Peak GPU (GB) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        rep, s, m = J(r / "run.json"), J(r / "score.json"), J(r / "mesh/info.json")
        m = m or (rep.get("mesh") or {}).get("info") or {}  # some runs are downloaded without the mesh folder
        mins = sum(v["seconds"] for v in rep.values()) / 60
        gpu = max(v["peak_gpu_mb"] for v in rep.values()) / 1024
        if s is None:
            bad = [k for k, v in rep.items() if not v["ok"]]
            L.append(f"| {r.parent.name} | {r.name} | **FAILED at {', '.join(bad) or 'unfinished'}** |||||||| | {mins:.0f} | {gpu:.1f} |"); continue
        f = lambda k: f"{s[k]['mean']:.2f} / {s[k]['p95']:.2f}"
        L.append(f"| {r.parent.name} | {r.name} | {f('result_to_truth_mm')} | {f('truth_to_result_mm')} | {f('visible_truth_to_result_mm')} | {s['size_error_percent']:+.2f}% | "
                 f"{'yes' if s['closed'] else 'NO'} | {s['through_holes']['result']} / {s['through_holes']['truth']} | {'-' if 'known_holes_open' not in s else 'yes' if all(s['known_holes_open']) else 'NO'} | "
                 f"{100 * m.get('filled_share_of_area', 0):.0f}% | {mins:.0f} | {gpu:.1f} |")
    (ROOT / "outputs/results.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
