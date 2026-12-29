"""Install-and-run check for the photo-to-3D tools on Google Colab (T4).

Each check is independent: one failure is recorded and the rest still run.
It ends by printing a report between two marker lines; send that back.
Numbers here only show that the tools work. They are NOT benchmark results.

Local dry run without a GPU:  python install_check.py --local WORKDIR
"""
import json, os, subprocess, sys, textwrap, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCAL = "--local" in sys.argv
WORK = Path(sys.argv[sys.argv.index("--local") + 1] if LOCAL else "/content/install_check").resolve()
WORK.mkdir(parents=True, exist_ok=True)
SCENE, PGSR, OUT = WORK / "scene", WORK / "pgsr", WORK / "pgsr_out"
PGSR_COMMIT = "de24f1a38b350387e8d8fe381b2cd70c1ae946e7"
GSPLAT_COMMIT = "512d366b67073d77ca099ede742683c165dfc23b"
DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
REPORT = {}
ONLY = set(filter(None, os.environ.get("CHECK_ONLY", "").split(",")))  # empty = run every check
LOCK = threading.Lock()


def sh(cmd, name, cwd=None, timeout=1800):
    """Run a command, log it to a file, print a heartbeat, raise with the useful lines on failure."""
    log = WORK / f"{name}.log"
    start = beat = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(0.5)
            if time.time() - beat > 20:
                beat = time.time()
                print(f"   ... {name} {beat - start:.0f}s", flush=True)
            if time.time() - start > timeout:
                p.kill()
                p.wait()
                raise RuntimeError(f"{name}: stopped after {timeout}s")
    text = log.read_text(errors="replace")
    if p.returncode:
        lines = text.splitlines()
        errors = [l for l in lines if "error" in l.lower()][:12]
        raise RuntimeError(f"{name} exit {p.returncode}\n" + "\n".join(errors + ["--- end of log ---"] + lines[-12:]))
    return text


def run_code(python, code, name, timeout=1800, cwd=None):
    path = WORK / f"{name}.py"
    path.write_text(textwrap.dedent(code))
    return sh([str(python), str(path)], name, cwd=cwd, timeout=timeout)


def last_json(text):
    return json.loads([l for l in text.splitlines() if l.startswith("{")][-1])


class PeakGPU:
    """Peak memory in use on the whole GPU, sampled about 5 times a second."""
    def __enter__(self):
        self.peak, self.stop = 0, False
        def poll():
            while not self.stop:
                r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                                   shell=True, capture_output=True, text=True)
                if r.returncode == 0:
                    self.peak = max(self.peak, int(r.stdout.split()[0]))
                time.sleep(0.2)
        self.t = threading.Thread(target=poll, daemon=True)
        self.t.start()
        return self
    def __exit__(self, *a):
        self.stop = True
        self.t.join()


def check(name, fn):
    if ONLY and name not in ONLY:
        return
    print(f"\n== {name}", flush=True)
    t = time.time()
    try:
        result = {"ok": True, **(fn() or {})}
    except Exception as e:
        result = {"ok": False, "error": str(e)[-3500:] or traceback.format_exc()[-1500:]}
    result["seconds"] = round(time.time() - t, 1)
    with LOCK:
        REPORT[name] = result
        (WORK / "report.json").write_text(json.dumps(REPORT, indent=1))
        print(f"-- {name}\n{json.dumps(result, indent=1)}", flush=True)


# ---------------------------------------------------------------- checks

def machine():
    q = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    return {"gpu": q("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
            "nvcc": q("PATH=$PATH:/usr/local/cuda/bin nvcc --version | grep release"), "gcc": q("gcc --version | head -1"),
            "python": sys.version.split()[0], "cpus": os.cpu_count(),
            "ram": q("free -g | awk 'NR==2{print $2\" GB\"}'"), "disk_free": q(f"df -h {WORK} | awk 'NR==2{{print $4}}'"),
            "torch": q(f"{sys.executable} -c 'import torch;print(torch.__version__,torch.cuda.is_available())'")}


def python_packages():
    jobs = [lambda: sh([sys.executable, "-m", "pip", "install", "-q", "open3d==0.20.0", "plyfile", "trimesh", "ninja"], "pip_main"),
            # Own environment: this wheel needs CUDA 12 libraries and Colab's torch uses CUDA 13.
            lambda: (sh(["uv", "venv", "--clear", "--python", sys.executable, str(WORK / "env_colmap")], "venv_colmap"),
                     sh(["uv", "pip", "install", "--python", str(WORK / "env_colmap/bin/python"),
                         "pycolmap-cuda12==4.2.1", "numpy"], "pip_colmap"))]
    with ThreadPoolExecutor(2) as ex:
        for f in [ex.submit(j) for j in jobs]:
            f.result()
    out = run_code(sys.executable, """
        import json, numpy, open3d, torch
        torch.zeros(1).cuda() + 1
        print(json.dumps({"numpy": numpy.__version__, "open3d": open3d.__version__, "torch_gpu_still_works": True}))
        """, "imports")
    return last_json(out)


def make_scene():
    """Photos of a bumpy, textured blob (radius about 1) with exactly known shape and cameras."""
    out = run_code(sys.executable, f"""
        import json, numpy as np, open3d as o3d
        from pathlib import Path
        from PIL import Image
        from concurrent.futures import ThreadPoolExecutor
        S = Path({str(SCENE)!r}); (S/"images").mkdir(parents=True, exist_ok=True); (S/"sparse").mkdir(exist_ok=True)
        rng = np.random.default_rng(0)
        mesh = o3d.geometry.TriangleMesh.create_sphere(1.0, 150)
        v = np.asarray(mesh.vertices)
        v = v * (1 + 0.10*np.sin(4*v[:,:1])*np.cos(5*v[:,1:2]) + 0.06*np.sin(6*v[:,2:3]+1))
        mesh.vertices = o3d.utility.Vector3dVector(v)
        o3d.io.write_triangle_mesh(str(S/"truth.ply"), mesh)
        waves = [(rng.normal(size=(24,3))*f, rng.uniform(0,6.28,24), rng.normal(size=(24,3))/f**0.4) for f in (4,10,25,50)]
        def paint(p):
            c = np.zeros_like(p)
            for k, ph, a in waves: c += np.sin(p@k.T + ph) @ a
            return 1/(1+np.exp(-0.6*c))
        scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        W, H, F = 800, 600, 1000.0
        sun = np.array([0.4,0.3,0.85]); sun /= np.linalg.norm(sun)
        u, w = np.meshgrid(np.arange(W)+.5, np.arange(H)+.5)
        d_cam = np.stack([(u-W/2)/F, (w-H/2)/F, np.ones_like(u)], -1).reshape(-1,3)
        def view(i):
            ring, k = divmod(i, 16)
            el, az = np.deg2rad([-20,15,50][ring]), 2*np.pi*(k+ring/3)/16
            C = 4*np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
            z = -C/4; x = np.cross(z,[0,0,1.]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z,x), z])
            d = d_cam @ R
            r = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C,d.shape), d],1).astype(np.float32)))
            t = r["t_hit"].numpy(); hit = np.isfinite(t)
            rgb = np.zeros((W*H,3)); n = r["primitive_normals"].numpy()[hit]
            rgb[hit] = paint(C + d[hit]*t[hit,None]) * (0.45+0.55*np.clip(n@sun,0,1))[:,None]
            im = np.concatenate([rgb, hit[:,None]],1).reshape(H,W,4)
            Image.fromarray((im*255).round().astype(np.uint8)).save(S/"images"/f"{{i:03d}}.png")
            return R, -R@C
        with ThreadPoolExecutor(4) as ex: poses = list(ex.map(view, range(48)))
        def quat(R):
            w = np.sqrt(max(0,1+np.trace(R)))/2
            if w > 1e-6: return [w,(R[2,1]-R[1,2])/(4*w),(R[0,2]-R[2,0])/(4*w),(R[1,0]-R[0,1])/(4*w)]
            val, vec = np.linalg.eigh((R+R.T)/2); return [0,*vec[:,-1]]
        with open(S/"sparse/images.txt","w") as f:
            for i,(R,t) in enumerate(poses): f.write(" ".join(map(str,[i+1,*quat(R),*t,1,f"{{i:03d}}.png"]))+"\\n\\n")
        (S/"sparse/cameras.txt").write_text(f"1 PINHOLE {{W}} {{H}} {{F}} {{F}} {{W/2}} {{H/2}}\\n")
        p = np.asarray(mesh.sample_points_uniformly(8000).points); c = (paint(p)*200).astype(int)
        p = p + rng.normal(size=p.shape)*0.02
        with open(S/"sparse/points3D.txt","w") as f:
            for i in range(len(p)): f.write(" ".join(map(str,[i+1,*p[i],*c[i],0.5]))+"\\n")
        print(json.dumps({{"photos": len(poses)}}))
        """, "make_scene")
    return last_json(out)


def colmap():
    """Find the cameras from the photos alone, then compare with the true ones."""
    py = sys.executable if LOCAL else WORK / "env_colmap/bin/python"
    with PeakGPU() as g:
        out = run_code(py, f"""
            import json, shutil, numpy as np, pycolmap
            from pathlib import Path
            S = Path({str(SCENE)!r}); W = Path({str(WORK)!r})/"sfm"
            shutil.rmtree(W, ignore_errors=True); W.mkdir()
            db = W/"db.db"
            pycolmap.extract_features(db, S/"images", camera_mode=pycolmap.CameraMode.SINGLE)
            pycolmap.match_exhaustive(db)
            recs = pycolmap.incremental_mapping(db, S/"images", W)
            rec = max(recs.values(), key=lambda r: r.num_reg_images())
            truth = {{}}
            for line in open(S/"sparse/images.txt"):
                e = line.split()
                if e:
                    q = np.array(list(map(float,e[1:5]))); w,x,y,z = q
                    R = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
                    truth[e[9]] = -R.T@np.array(list(map(float,e[5:8])))
            ims = [im for im in rec.images.values() if im.has_pose]
            a = np.array([im.projection_center() for im in ims]); b = np.array([truth[im.name] for im in ims])
            ma, mb = a.mean(0), b.mean(0); U,D,Vt = np.linalg.svd((b-mb).T@(a-ma)); s = np.diag([1,1,np.sign(np.linalg.det(U@Vt))])
            R = U@s@Vt; k = (D*np.diag(s)).sum()/((a-ma)**2).sum()
            err = np.linalg.norm(k*(a-ma)@R.T + mb - b, axis=1)
            print(json.dumps({{"pycolmap": pycolmap.__version__, "built_with_cuda": bool(pycolmap.has_cuda), "models": len(recs),
                "cameras_found": len(ims), "cameras_total": len(truth), "reprojection_px": round(rec.compute_mean_reprojection_error(),3),
                "camera_position_error_percent_of_distance": round(float(err.mean()/4*100),4)}}))
            """, "colmap", timeout=900)
    return {**last_json(out), "peak_gpu_mb": g.peak}


def pgsr_build():
    if not PGSR.exists():
        sh(f"git clone -q https://github.com/zju3dv/PGSR {PGSR}", "pgsr_clone")
    sh(f"git checkout -q -f {PGSR_COMMIT}", "pgsr_checkout", cwd=PGSR)
    # Patch 1: PyTorch3D is imported for a single function; supply just that function.
    (PGSR / "utils/quat.py").write_text(textwrap.dedent("""
        import torch
        def quaternion_to_matrix(q):
            w, x, y, z = torch.unbind(q, -1)
            s = 2.0 / (q * q).sum(-1)
            return torch.stack((1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w), s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w),
                                s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)), -1).reshape(q.shape[:-1] + (3, 3))
        """))
    def edit(rel, old, new):
        p = PGSR / rel
        t = p.read_text()
        if old not in t:
            raise RuntimeError(f"patch target missing in {rel}")
        p.write_text(t.replace(old, new, 1))
    edit("scene/gaussian_model.py", "from pytorch3d.transforms import", "from utils.quat import")
    # Patches 2 and 3: headers that newer compilers no longer include by themselves.
    edit("submodules/simple-knn/simple_knn.cu", '#include "cuda_runtime.h"', '#include <cfloat>\n#include <cstdint>\n#include "cuda_runtime.h"')
    edit("submodules/diff-plane-rasterization/cuda_rasterizer/rasterizer.h", "#include <vector>", "#include <cstdint>\n#include <vector>")
    if LOCAL:
        return {"patched_only": True}
    def build(n):
        sh([sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation", "--no-deps", f"./submodules/{n}"], f"build_{n}", cwd=PGSR)
    with ThreadPoolExecutor(2) as ex:
        for f in [ex.submit(build, n) for n in ("simple-knn", "diff-plane-rasterization")]:
            f.result()
    run_code(sys.executable, "import torch, simple_knn._C, diff_plane_rasterization", "pgsr_import")


def pgsr_run():
    """Short training run with every loss switched on early, then mesh extraction and a rough score."""
    with PeakGPU() as g:
        t = time.time()
        sh([sys.executable, "train.py", "-s", str(SCENE), "-m", str(OUT), "--iterations", "2000", "--densify_until_iter", "1500",
            "--single_view_weight_from_iter", "800", "--multi_view_weight_from_iter", "800", "--multi_view_max_dis", "3",
            "--save_iterations", "2000", "--test_iterations", "2000"], "pgsr_train", cwd=PGSR)
        train = time.time() - t
        sh([sys.executable, "render.py", "-m", str(OUT), "--skip_test", "--max_depth", "8", "--voxel_size", "0.015"],
           "pgsr_mesh", cwd=PGSR)
    out = run_code(sys.executable, f"""
        import json, numpy as np, open3d as o3d
        def dist(a, b):
            s = o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(b))
            p = np.asarray(a.sample_points_uniformly(50000).points, np.float32)
            d = s.compute_distance(o3d.core.Tensor(p)).numpy()
            return [round(float(d.mean()),4), round(float(np.percentile(d,95)),4)]
        m = o3d.io.read_triangle_mesh({str(OUT / "mesh/tsdf_fusion_post.ply")!r}); t = o3d.io.read_triangle_mesh({str(SCENE / "truth.ply")!r})
        print(json.dumps({{"triangles": len(m.triangles), "object_radius": 1, "result_to_truth_mean_p95": dist(m,t), "truth_to_result_mean_p95": dist(t,m)}}))
        """, "pgsr_score")
    return {**last_json(out), "train_seconds": round(train), "peak_gpu_mb": g.peak}


def gsplat():
    """Commercial-friendly (Apache-2.0) renderer, as a possible replacement for PGSR's."""
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
        f"git+https://github.com/nerfstudio-project/gsplat@{GSPLAT_COMMIT}"], "gsplat_build", timeout=2400)
    out = run_code(sys.executable, """
        import json, torch, gsplat
        n = 2000; r = lambda *s: torch.rand(*s, device="cuda")
        p = (r(n,3)-.5).requires_grad_(); K = torch.tensor([[[300.,0,160],[0,300,120],[0,0,1]]], device="cuda")
        V = torch.eye(4, device="cuda")[None].clone(); V[0,2,3] = 3
        out = gsplat.rasterization_2dgs(p, r(n,4), r(n,3)*.05, r(n), r(n,3), V, K, 320, 240)
        out[0].sum().backward()
        print(json.dumps({"gsplat": gsplat.__version__, "gradient_ok": bool(p.grad.abs().sum() > 0)}))
        """, "gsplat_run")
    return last_json(out)


def sam2():
    """SAM 2.1 through the transformers package that Colab already has."""
    with PeakGPU() as g:
        out = run_code(sys.executable, f"""
            import json, numpy as np, torch
            from PIL import Image
            from transformers import Sam2Model, Sam2Processor
            rgba = Image.open({str(SCENE / "images/020.png")!r}); truth = np.array(rgba)[...,3] > 127
            name = "facebook/sam2.1-hiera-small"
            m = Sam2Model.from_pretrained(name).to("cuda").eval(); p = Sam2Processor.from_pretrained(name)
            x = p(images=rgba.convert("RGB"), input_boxes=[[[150,50,650,550]]], return_tensors="pt").to("cuda")
            with torch.no_grad(): y = m(**x, multimask_output=False)
            mask = p.post_process_masks(y.pred_masks.cpu(), x["original_sizes"].cpu())[0].numpy().reshape(-1, *truth.shape)[0] > 0
            print(json.dumps({{"model": name, "overlap_with_true_mask": round(float((mask&truth).sum()/(mask|truth).sum()),4)}}))
            """, "sam2")
    return {**last_json(out), "peak_gpu_mb": g.peak}


def da3_install():
    """Own environment, because DA3 asks for older package versions than Colab ships."""
    env = WORK / "env_da3"
    sh(["uv", "venv", "--clear", "--system-site-packages", "--python", sys.executable, str(env)], "venv_da3")
    pip = ["uv", "pip", "install", "--python", str(env / "bin/python")]
    sh(pip + ["--no-deps", f"git+https://github.com/ByteDance-Seed/Depth-Anything-3@{DA3_COMMIT}"], "da3_install")
    sh(pip + ["addict", "einops", "omegaconf", "e3nn", "evo", "moviepy==1.0.3", "pillow_heif", "pycolmap==4.2.1", "plyfile", "trimesh"], "da3_deps")


def da3_run():
    """DA3-BASE: the largest any-view DA3 model whose weights allow commercial use."""
    env = WORK / "env_da3"
    with PeakGPU() as g:
        out = run_code(env / "bin/python", f"""
            import json, torch
            from pathlib import Path
            from depth_anything_3.api import DepthAnything3
            m = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to("cuda")
            r = m.inference([str(p) for p in sorted(Path({str(SCENE / "images")!r}).glob("*.png"))[:16]])
            print(json.dumps({{"depth_shape": list(r.depth.shape), "camera_shape": list(r.extrinsics.shape)}}))
            """, "da3_run")
    return {**last_json(out), "peak_gpu_mb": g.peak}


check("machine", machine)
if not LOCAL:
    check("python_packages", python_packages)
# Independent of each other, so overlap them. GPU runs stay one at a time to keep memory readings honest.
side_by_side = [("make_scene", make_scene), ("pgsr_build", pgsr_build)] + ([] if LOCAL else [("da3_install", da3_install)])
with ThreadPoolExecutor(3) as pool:
    list(pool.map(lambda c: check(*c), side_by_side))
check("colmap", colmap)
if not LOCAL:
    check("pgsr_run", pgsr_run)
    check("sam2", sam2)
    check("da3_run", da3_run)
    check("gsplat", gsplat)
print("\n===== REPORT START =====\n" + json.dumps(REPORT, indent=1) + "\n===== REPORT END =====")
