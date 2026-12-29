"""Run test sets on Colab in a way that survives lost connections.

python colab/bench.py TAG set:height_mm [set:height_mm ...] [--gpu L4] [--args "ARGS FOR p3d/run.py"] [--pgsr]

- The work runs detached on the Colab machine, so a dropped connection here does not stop it.
- After every finished stage a checkpoint is copied to outputs/TAG/ on this laptop.
- If the machine itself is lost, a new one is started and continues from the last checkpoint (4 tries at most;
  every try after the first uses a T4, which is the easiest to get).
- Never starts, and stops early, if the balance is below MIN_UNITS. The machine is always shut down at the end.
"""
import argparse, json, re, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_UNITS, S, REMOTE = 200, "p3d-bench", "/content/p3d_bench"  # S is replaced by --name


def colab(*c, timeout=300, stdin=None):
    try:
        r = subprocess.run(["colab", *map(str, c)], input=stdin, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def remote(code, timeout=120):
    return colab("exec", "-s", S, "--timeout", timeout, stdin=code, timeout=timeout + 30)


def usage():
    out = colab("usage")[1]
    f = lambda p: float(m.group(1)) if (m := re.search(p, out)) else None
    return f(r"balance: ([\d.]+)"), f(r"rate: ([\d.]+)")


def fetch(name, out, have):
    """Copy one checkpoint here if it changed. Written to a side file first so a cut-off copy cannot replace a good one."""
    tmp = out / f"{name}.part"
    if colab("download", "-s", S, f"{REMOTE}/{name}.tgz", tmp, timeout=900)[0] or not tmp.exists():
        return
    try:
        with tarfile.open(tmp) as t:
            t.getnames()
            shutil.rmtree(out / name, ignore_errors=True); t.extractall(out / name, filter="data")
        tmp.replace(out / f"{name}.tgz")
        print(f"   saved checkpoint for {name}: {have}", flush=True)
    except (tarfile.TarError, EOFError, OSError) as e:
        print("   checkpoint copy was damaged, will retry:", e, flush=True)


def upload(path, piece=25 * 2**20):
    """Send a file in small pieces, trying each up to 4 times: one big upload can time out on a slow connection."""
    with open(path, "rb") as f:
        for i, data in enumerate(iter(lambda: f.read(piece), b"")):
            part = path.with_name(f"in.tgz.{i:03d}"); part.write_bytes(data)
            for attempt in range(4):
                code, msg = colab("upload", "-s", S, part, f"/content/{part.name}", timeout=600)
                if not code:
                    break
                time.sleep(5)
            else:
                print("upload failed:", msg[-300:], flush=True); return False
            part.unlink()
    print(f"   uploaded {path.stat().st_size / 1e6:.0f} MB", flush=True)
    return True


def one_machine(a, gpu, sets, out):
    """Returns True when finished, False if the machine was lost, None if out of budget."""
    code, msg = colab("new", "-s", S, "--gpu", gpu, timeout=400)
    if code:
        print(f"could not start {gpu}:", msg[-300:], flush=True)
        colab("stop", "-s", S)  # in case it was handed over just after we gave up
        return False
    try:
        print("GPU", gpu, "| balance, units per hour:", usage(), flush=True)
        with tempfile.TemporaryDirectory() as td:
            b = Path(td) / "p3d_bench"
            (b / "sets").mkdir(parents=True)
            shutil.copytree(ROOT / "p3d", b / "p3d", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(ROOT / "colab/bench_job.py", b)
            (b / "job.json").write_text(json.dumps({"sets": sets, "args": a.args, "pgsr": a.pgsr}))
            for s in sets:
                shutil.copytree(ROOT / f"data/bench/sets/{s}/photos", b / f"sets/{s}/photos")
                if (out / f"{s}.tgz").exists():
                    shutil.copy(out / f"{s}.tgz", b / f"{s}.tgz")
            with tarfile.open(Path(td) / "in.tgz", "w:gz", compresslevel=1) as t:
                t.add(b, "p3d_bench")
            if not upload(Path(td) / "in.tgz"):
                return False
        remote(f"import subprocess\nsubprocess.run('cat /content/in.tgz.* | tar xz -C /content', shell=True, check=True)\n"
               f"subprocess.Popen('nohup python3 {REMOTE}/bench_job.py > {REMOTE}/job.log 2>&1 &', shell=True)", 600)
        pos, misses, saved, tick = 0, 0, {}, 0
        while True:
            time.sleep(20)
            tick += 1
            code, txt = remote(f"import json\nfrom pathlib import Path\nR = Path('{REMOTE}')\nf = open(R / 'job.log', 'rb'); f.seek({pos}); t = f.read()\n"
                               "print('@@' + json.dumps({'pos': f.tell(), 'log': t.decode(errors='replace'),\n"
                               " 'state': json.loads((R / 'state.json').read_text()) if (R / 'state.json').exists() else {}}))", 60)
            line = next((l for l in txt.splitlines() if l.startswith("@@")), None)
            if code or not line:
                misses += 1
                print(f"   no answer from Colab ({misses})", flush=True)
                alive = S in colab("sessions")[1]
                if (not alive and misses >= 3) or misses >= 15:
                    return False
                continue
            misses, d = 0, json.loads(line[2:])
            pos = d["pos"]
            with open(out / f"job_{S}.log", "a") as f:
                f.write(d["log"])
            for l in d["log"].splitlines():
                if l.startswith(("==", "##", "{", "Stage")):
                    print(l[:700], flush=True)
            for s, stage in d["state"].get("checkpoints", {}).items():
                if saved.get(s) != stage:
                    fetch(s, out, stage); saved[s] = stage
            if d["state"].get("done"):
                return True
            if tick % 15 == 0 and (u := usage()[0]) is not None and u < MIN_UNITS:
                print("Balance below limit, stopping"); return None
    finally:
        colab("stop", "-s", S); print(colab("sessions")[1].strip()[-200:], "| balance:", usage()[0], flush=True)


def main():
    global S
    p = argparse.ArgumentParser(); p.add_argument("--name", default=S, help="session name; use different ones to run side by side")
    p.add_argument("tag"); p.add_argument("sets", nargs="+"); p.add_argument("--gpu", default="T4")
    p.add_argument("--args", default=""); p.add_argument("--pgsr", action="store_true")
    a = p.parse_args(); S = a.name
    out = ROOT / "outputs" / a.tag; out.mkdir(parents=True, exist_ok=True)
    sets = dict(x.split(":") for x in a.sets)
    if S in colab("sessions")[1]:
        raise SystemExit(f"A session called {S} is already running; not starting a second one.")
    for gpu in (a.gpu, "T4", "T4", "T4"):
        bal = usage()[0]
        if bal is None or bal < MIN_UNITS:
            raise SystemExit(f"Balance is {bal}: not starting")
        r = one_machine(a, gpu, sets, out)
        if r is not False:
            raise SystemExit(0 if r else 3)
        print("Machine lost or unavailable; continuing from the last checkpoint", flush=True)
    raise SystemExit("Gave up after four tries")


main()
