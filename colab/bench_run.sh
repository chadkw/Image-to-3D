#!/bin/bash
# Run test sets on one Colab T4 and always shut it down afterwards.
# colab/bench_run.sh TAG "ARGS FOR p3d/run.py" set:height_mm [set:height_mm ...]     EXTRA_CHECKS=a,b to also run install checks
set -u
cd "$(dirname "$0")/.."
TAG=$1; ARGS=$2; shift 2
MIN_UNITS=200
units=$(colab usage | grep -oP 'balance: \K[0-9.]+')
awk "BEGIN{exit !($units >= $MIN_UNITS)}" || { echo "Balance $units is below $MIN_UNITS: not starting"; exit 3; }
N=p3d-bench; O=outputs/$TAG; mkdir -p "$O"; TMP=$(mktemp -d)
trap 'colab stop -s $N; colab sessions; colab usage; rm -rf "$TMP"' EXIT
python3 - "$TAG" "$ARGS" "$@" > "$TMP/job.json" <<'P'
import json, sys
print(json.dumps({"tag": sys.argv[1], "args": sys.argv[2], "sets": dict(x.split(":") for x in sys.argv[3:])}))
P
mkdir "$TMP/p3d_bench" "$TMP/p3d_bench/sets"; cp -r p3d "$TMP/job.json" "$TMP/p3d_bench/"
for x in "$@"; do mkdir "$TMP/p3d_bench/sets/${x%:*}"; cp -r "data/bench/sets/${x%:*}/photos" "$TMP/p3d_bench/sets/${x%:*}/"; done
tar czf "$TMP/in.tgz" -C "$TMP" p3d_bench
colab new -s $N --gpu T4 || exit 1
colab upload -s $N "$TMP/in.tgz" /content/in.tgz || exit 1
echo "import subprocess; print(subprocess.run('tar xzf /content/in.tgz -C /content && ls /content/p3d_bench', shell=True, capture_output=True, text=True))" | colab exec -s $N --timeout 300
colab exec -s $N --timeout 900 -f colab/bench_remote.py 2>&1 | tee "$O/run.log"
for x in "$@"; do s=${x%:*}; colab download -s $N /content/p3d_bench/$s.tgz "$O/$s.tgz" && mkdir -p "$O/$s" && tar xzf "$O/$s.tgz" -C "$O/$s"; done
if [ -n "${EXTRA_CHECKS:-}" ]; then colab exec -s $N --timeout 900 --env CHECK_ONLY="$EXTRA_CHECKS" -f colab/install_check.py 2>&1 | tee "$O/checks.log"; fi
