"""Run p3d/guess_shape.py on Colab: python colab/guess.py IN_DIR OUT_DIR [--gpu T4] [--minutes 60]
Checks the balance first (never below 200 units) and always shuts the machine down."""
import argparse, re, subprocess, tarfile, tempfile, time
from pathlib import Path

ROOT, S = Path(__file__).resolve().parents[1], "p3d-guess"
TRIPOSG = "a2fce33522cebc080247ad35ab811aeeedc19581"


def colab(*c, stdin=None, timeout=300):
    try:
        r = subprocess.run(["colab", *map(str, c)], input=stdin, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def balance():
    m = re.search(r"balance: ([\d.]+)", colab("usage")[1])
    return float(m.group(1)) if m else 0


p = argparse.ArgumentParser(); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
p.add_argument("--gpu", default="T4"); p.add_argument("--minutes", type=int, default=60); a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
if balance() < 200:
    raise SystemExit("Balance below 200 units or unknown: not starting")
if S in colab("sessions")[1]:
    raise SystemExit("Already running")
try:
    code, msg = colab("new", "-s", S, "--gpu", a.gpu, timeout=400)
    if code:
        raise SystemExit("No machine: " + msg[-300:])
    print("== machine started", flush=True)
    with tempfile.TemporaryDirectory() as t:
        with tarfile.open(f"{t}/in.tgz", "w:gz") as z:
            z.add(a.src, "in"); z.add(ROOT / "p3d/guess_shape.py", "guess_shape.py")
        if colab("upload", "-s", S, f"{t}/in.tgz", "/content/in.tgz", timeout=300)[0]:
            raise SystemExit("Upload failed")
    job = (f"cd /content && tar xzf in.tgz && mkdir -p TripoSG && cd TripoSG && git init -q && "
           f"git fetch -q --depth 1 https://github.com/VAST-AI-Research/TripoSG {TRIPOSG} && git checkout -q FETCH_HEAD && rm -rf triposg/flashvdm && cd .. && "
           "pip install -q diffusers jaxtyping typeguard omegaconf 'trimesh==4.*' scikit-image fast-simplification && pip freeze | grep -iE '^(diffusers|transformers|torch|jaxtyping|typeguard|omegaconf)=' && "
           "python3 guess_shape.py in out --triposg /content/TripoSG; echo \"== EXIT $?\"")
    colab("exec", "-s", S, stdin=f"import subprocess\nsubprocess.Popen(['bash', '-c', {job!r}], stdout=open('/content/job.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)")
    pos, end, tick = 0, time.time() + a.minutes * 60, 0
    while time.time() < end:
        time.sleep(15); tick += 1
        code, txt = colab("exec", "-s", S, stdin=f"f = open('/content/job.log', 'rb'); f.seek({pos}); t = f.read(); print('@@%d@@' % f.tell() + t.decode(errors='replace'))", timeout=90)
        m = re.search(r"@@(\d+)@@(.*)", txt, re.S)
        if code or not m:
            print("   no answer", flush=True); continue
        pos = int(m[1])
        if m[2].strip():
            print(m[2].strip()[-3000:], flush=True)
        if "== EXIT" in m[2]:
            break
        if tick % 20 == 0 and 0 < balance() < 200:
            print("== balance below limit, stopping", flush=True); break
    else:
        print("== TIME LIMIT", flush=True)
    colab("exec", "-s", S, stdin="import subprocess\nsubprocess.run('cd /content && tar czf out.tgz out job.log', shell=True)")
    for attempt in range(4):  # a cut-off copy must not count as done: the machine is deleted right after this
        code = colab("download", "-s", S, "/content/out.tgz", a.out / "out.tgz", timeout=600)[0]
        try:
            with tarfile.open(a.out / "out.tgz") as z:
                z.getnames(); z.extractall(a.out, filter="data")
            break
        except (tarfile.TarError, EOFError, OSError) as e:
            print("== download try", attempt + 1, "failed:", code, e, flush=True)
finally:
    colab("stop", "-s", S); print("== stopped.", colab("sessions")[1].strip()[-120:], "| balance", balance(), flush=True)
