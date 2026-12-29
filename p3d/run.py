"""Run the whole pipeline on a work folder. Finished stages are skipped, so an interrupted run can simply be repeated.

python p3d/run.py WORK --height-mm 95 [--surface surface_colmap.py] [--colmap-python PATH] [--redo mesh]

WORK/photos must hold the photos. To use your own stage, pass its script, e.g. --surface my_surface.py.
"""
import argparse, json, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DONE = {"cameras": "cameras/cameras.json", "masks": "masks/info.json", "surface": "surface/info.json", "mesh": "mesh/info.json",
        "scale": "final/report.json", "color": "final/color.json"}


def gpu_mb():
    r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 else 0


def stage(name, cmd, work):
    log, t, peak = work / f"{name}.log", time.time(), 0
    print(f"== {name}", flush=True)
    with open(log, "w") as f:
        p = subprocess.Popen(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT)
        beat = t
        while p.poll() is None:
            peak = max(peak, gpu_mb()); time.sleep(0.3)
            if time.time() - beat > 25:
                beat = time.time(); print(f"   ... {beat - t:.0f}s", flush=True)
    lines = log.read_text(errors="replace").splitlines()
    r = {"ok": p.returncode == 0, "seconds": round(time.time() - t, 1), "peak_gpu_mb": peak}
    found = [l for l in lines if l.startswith("{")]
    r["info"] = json.loads(found[-1]) if r["ok"] and found else None
    if not r["ok"]:
        r["error"] = lines[-15:]
    print(json.dumps(r), flush=True)
    return r


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("--height-mm"); a.add_argument("--longest-mm")
    a.add_argument("--siftgpu", action="store_true", help="find points with SiftGPU: its license BANS commercial use")
    a.add_argument("--features", default="sift"); a.add_argument("--surface", default="surface_colmap.py")
    a.add_argument("--surface-args", default=""); a.add_argument("--mesh-args", default="")
    a.add_argument("--colmap-python", default=sys.executable)
    a.add_argument("--until", default="", choices=["", *DONE], help="stop after this stage; run again without it to continue")
    a.add_argument("--redo", default="", help="run this stage and everything after it again")
    a = a.parse_args()
    size = ["--height-mm", a.height_mm] if a.height_mm else ["--longest-mm", a.longest_mm]
    surf_py = a.colmap_python if "colmap" in a.surface else sys.executable
    surface = Path(a.surface) if Path(a.surface).exists() else HERE / a.surface
    cmds = {"cameras": [a.colmap_python, HERE / "cameras.py", a.work, "--features", a.features, *(["--siftgpu"] if a.siftgpu else [])],
            "masks": [sys.executable, HERE / "masks.py", a.work],
            "surface": [surf_py, surface, a.work, *a.surface_args.split()],
            "mesh": [sys.executable, HERE / "mesh.py", a.work, *a.mesh_args.split()],
            "scale": [sys.executable, HERE / "scale.py", a.work, *size],
            "color": [sys.executable, HERE / "color.py", a.work]}
    rep_path = a.work / "run.json"
    rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    redo = False
    for name, cmd in cmds.items():
        redo = redo or name == a.redo
        if (a.work / DONE[name]).exists() and rep.get(name, {}).get("ok") and not redo:
            print(f"== {name}: already done")
            if name == a.until:
                break
            continue
        redo = True  # anything after a stage that ran again is out of date
        rep[name] = stage(name, cmd, a.work)
        rep_path.write_text(json.dumps(rep, indent=1))
        if not rep[name]["ok"]:
            raise SystemExit(f"Stage '{name}' failed; see {a.work / (name + '.log')}")
        if name == "cameras" and (rep[name]["info"] or {}).get("sides_may_be_merged"):
            print("WARNING: two sides that look alike were probably merged, so the result may be wrong. Use a patterned surface under the object.", flush=True)
        if name == a.until:
            break
    print(f"Stopped after {a.until}, as asked" if a.until else f"Finished: {a.work / 'final'}")


if __name__ == "__main__":
    main()
