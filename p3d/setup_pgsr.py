"""Fetch, patch and build PGSR (research use only). python setup_pgsr.py FOLDER"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "de24f1a38b350387e8d8fe381b2cd70c1ae946e7"
QUAT = '''import torch
def quaternion_to_matrix(q):
    w, x, y, z = torch.unbind(q, -1)
    s = 2.0 / (q * q).sum(-1)
    return torch.stack((1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w), s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w),
                        s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)), -1).reshape(q.shape[:-1] + (3, 3))
'''
root = Path(sys.argv[1]).resolve()
run = lambda *c, **k: subprocess.run(list(map(str, c)), check=True, **k)
if not root.exists():
    run("git", "clone", "-q", "https://github.com/zju3dv/PGSR", root)
run("git", "checkout", "-q", "-f", COMMIT, cwd=root)
(root / "utils/quat.py").write_text(QUAT)  # replaces PyTorch3D, which PGSR uses for this one function
for rel, old, new in [
        ("scene/gaussian_model.py", "from pytorch3d.transforms import", "from utils.quat import"),
        ("submodules/simple-knn/simple_knn.cu", '#include "cuda_runtime.h"', '#include <cfloat>\n#include <cstdint>\n#include "cuda_runtime.h"'),
        ("submodules/diff-plane-rasterization/cuda_rasterizer/rasterizer.h", "#include <vector>", "#include <cstdint>\n#include <vector>")]:
    t = (root / rel).read_text()
    assert old in t, rel
    (root / rel).write_text(t.replace(old, new, 1))
run(sys.executable, "-m", "pip", "install", "-q", "open3d==0.20.0", "plyfile", "trimesh", "ninja")
with ThreadPoolExecutor(2) as ex:
    list(ex.map(lambda n: run(sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", f"./submodules/{n}", cwd=root),
                ("simple-knn", "diff-plane-rasterization")))
run(sys.executable, "-c", "import torch, simple_knn._C, diff_plane_rasterization")
