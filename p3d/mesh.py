"""Stage: turn distance maps and outlines into one closed mesh.

Space is split into small cubes and each cube is decided by evidence:
  empty   if photos see past it, if it falls outside the object's outline, or if it is below the table
  solid   if it lies behind a measured surface, or if no photo says otherwise
The mesh is the border between empty and solid, so it is always closed and real holes stay open. Border areas that no
distance map supports are recorded as "filled": they come from the outlines or the table, not from measurement.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, trimesh
from PIL import Image
from scipy import ndimage
from skimage import measure
from common import focus_point, load_cameras, table_plane


def signed_px(mask):
    """Pixels from the outline: positive outside the object."""
    return ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)


def tunnels(solid):
    """Loops in a block of cubes, counted with cubes that touch only at an edge or corner as apart, then as joined.

    The mesh maker may treat such contacts either way, so both counts matter.
    """
    return np.array([1 - measure.euler_number(solid, connectivity=c) for c in (1, 3)])


def remove_false_loops(val, pinhole, strand):
    """Fill tunnels narrower than `pinhole` cubes and cut strands thinner than `strand` cubes that form a loop.

    Both are noise: real holes and handles are far wider. A spot is changed only if that removes a loop, so fine
    surface detail is left alone. Returns the new field and how many (tunnels, strands) were fixed.
    """
    edt, touching = ndimage.distance_transform_edt, ndimage.generate_binary_structure(3, 3)
    out, fixed = val.copy(), []
    for width, fill in ((strand, False), (pinhole, True)):
        fixed.append(0)
        if width <= 0:
            continue
        r = width / 2
        p = int(np.ceil(r)) + 1
        solid = np.pad(out < 0, p)
        part = solid if fill else ~solid             # cutting strands is filling "tunnels" of the empty space
        smooth = edt(edt(~part) <= r) > r
        spots = (smooth & ~part)[p:-p, p:-p, p:-p]
        lab, _ = ndimage.label(spots, touching)
        for i, box in enumerate(ndimage.find_objects(lab), 1):
            win = tuple(slice(max(0, b.start - 2), b.stop + 2) for b in box)
            spot, before = lab[win] == i, out[win] < 0
            after = before | spot if fill else before & ~spot
            # Inside this small window the change in loop count equals the change for the whole object.
            gain = tunnels(np.pad(before, 1)) - tunnels(np.pad(after, 1))
            if gain.max() > 0 and gain.min() >= 0:
                out[win] = np.where(spot, -0.05 if fill else 0.05, out[win]); fixed[-1] += int(gain.max())
    return out, {"tunnels": fixed[1], "strands": fixed[0]}


def tidy(m, tol):
    """Merge needless tiny triangles, moving the surface by at most tol, and make sure it stays closed when saved.

    Points that nearly touch would merge when the file is loaded, which opens the mesh, so snap them together first.
    """
    from manifold3d import Manifold, Mesh
    for grow in (1, 2, 4):
        s = Manifold(Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))).simplify(tol * grow).to_mesh()
        t = trimesh.Trimesh(np.asarray(s.vert_properties)[:, :3].astype(np.float32), np.asarray(s.tri_verts), process=False)
        r = trimesh.Trimesh(t.vertices, t.faces, process=True, validate=True)
        r = max(r.split(only_watertight=False), key=lambda p: abs(p.volume))
        if r.is_watertight and r.is_winding_consistent:
            return r
    print("warning: could not tidy the mesh, keeping the full one")
    return m


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("--res", type=int, default=320, help="cubes along the longest side")
    a.add_argument("--trunc", type=float, default=4.0, help="blend distance, in cubes")
    a.add_argument("--outline-slack", type=float, default=2.0, help="pixels an outline may be wrong by")
    a.add_argument("--min-views", type=int, default=3)
    a.add_argument("--pinhole", type=float, default=8, help="fill tunnels narrower than this many cubes")
    a.add_argument("--strand", type=float, default=4, help="cut looping strands thinner than this many cubes")
    a.add_argument("--support", type=float, default=0.7, help="ignore distances with less than this share of measured neighbours")
    a.add_argument("--simplify", type=float, default=0.05, help="how far tidying may move the surface, in cubes")
    a.add_argument("--save-field", action="store_true", help="also save the block of cubes before false loops are removed")
    a = a.parse_args()
    t0, dev = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    cams = load_cameras(a.work)
    views, seen_share = [], []
    for k, c in cams.items():
        s = Path(k).stem
        m = np.array(Image.open(a.work / f"masks/{s}.png").convert("L")) > 127
        d = np.load(a.work / f"surface/{s}.npy")
        on = np.array(Image.fromarray(m).resize(d.shape[::-1], Image.NEAREST))
        if on.any():
            seen_share.append(float((d[on] > 0).mean()))
        P = T(c["K"]) @ torch.cat([T(c["R"]), T(c["t"])[:, None]], 1)
        # Distances straddling the outline mix object and background, so ignore the outermost pixels.
        inner = np.array(Image.fromarray(ndimage.binary_erosion(m, iterations=2)).resize(d.shape[::-1], Image.NEAREST))
        if a.support > 0:  # lone specks of distance on blank surfaces are mostly wrong, and dig pits
            near = ndimage.uniform_filter((inner & (d > 0)).astype(np.float32), 15)
            room = ndimage.uniform_filter(inner.astype(np.float32), 15)
            inner = inner & (near >= a.support * room)
        views.append(dict(P=P, R=T(c["R"][2]), tz=float(c["t"][2]), f=float(c["K"][0, 0]), w=c["width"], h=c["height"],
                          sd=T(np.clip(signed_px(m), -60, 60)), d=T(np.where(inner, d, 0)),
                          inside_frame=not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())))
    plane = table_plane(np.load(a.work / "cameras/points.npy"), cams)

    def sample(img, uv, v, mode):
        g = torch.stack([uv[:, 0] / v["w"], uv[:, 1] / v["h"]], -1) * 2 - 1
        return F.grid_sample(img[None, None], g[None, None], mode=mode, padding_mode="border", align_corners=False)[0, 0, 0]

    def evaluate(X, trunc):
        """Field over points X: +1 empty, -1 solid. Also returns whether a distance map backs each value."""
        num, wt = torch.zeros(len(X), device=dev), torch.zeros(len(X), device=dev)
        out1 = torch.full((len(X),), -1e9, device=dev); out2 = out1.clone()
        for v in views:
            uvw = X @ v["P"][:, :3].T + v["P"][:, 3]
            z, uv = uvw[:, 2], uvw[:, :2] / uvw[:, 2:]
            ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < v["w"]) & (uv[:, 1] < v["h"])
            o = torch.where(ok, (sample(v["sd"], uv, v, "bilinear") - a.outline_slack) * z / v["f"], torch.full_like(z, -1e9))
            out2 = torch.maximum(out2, torch.minimum(out1, o)); out1 = torch.maximum(out1, o)
            d = sample(v["d"], uv, v, "nearest")
            s = d - z
            use = ok & (d > 0) & (s > -trunc)
            num += torch.where(use, (s / trunc).clamp(-1, 1), torch.zeros_like(s)); wt += use
        measured = wt >= a.min_views
        depth = torch.where(measured, num / wt.clamp(min=1), -torch.ones_like(num))
        hull = (out2 / trunc).clamp(-1, 1)  # two photos must agree before an outline cuts anything
        val = torch.maximum(depth, hull)
        table = -torch.ones_like(val)
        if plane is not None:
            table = (-(X @ T(plane[0]) + plane[1]) / trunc).clamp(-1, 1)
            val = torch.maximum(val, table)
        # Measured = the distance maps on their own put the surface within about one cube of here.
        return val, measured & (depth.abs() < 1.2 / a.trunc)

    def grid(lo, hi, step):
        n = [int(np.ceil((h - l) / step)) + 1 for l, h in zip(lo, hi)]
        val = np.empty(n, np.float32)
        ys, zs = T(lo[1] + step * np.arange(n[1])), T(lo[2] + step * np.arange(n[2]))
        yz = torch.stack(torch.meshgrid(ys, zs, indexing="ij"), -1).reshape(-1, 2)
        for i0 in range(0, n[0], 8):
            xs = T(lo[0] + step * np.arange(i0, min(n[0], i0 + 8)))
            X = torch.cat([xs.repeat_interleave(len(yz))[:, None], yz.repeat(len(xs), 1)], 1)
            val[i0:i0 + 8] = evaluate(X, a.trunc * step)[0].reshape(len(xs), n[1], n[2]).cpu().numpy()
        return val

    # Coarse pass finds the object's extent, fine pass makes the mesh.
    f = focus_point(cams)
    half = 0.5 * np.mean([np.linalg.norm(-c["R"].T @ c["t"] - f) for c in cams.values()])
    step = 2 * half / 96
    lab, n = ndimage.label(grid(f - half, f + half, step) < 0)
    if n == 0:
        raise SystemExit("Nothing solid found: check the masks.")
    big = np.argwhere(lab == 1 + np.argmax(ndimage.sum(lab > 0, lab, range(1, n + 1))))
    lo, hi = f - half + step * (big.min(0) - 2), f - half + step * (big.max(0) + 2)
    step = (hi - lo).max() / a.res
    val = ndimage.gaussian_filter(grid(lo, hi, step), 0.7)
    lab, n = ndimage.label(val < 0)
    keep = lab == 1 + np.argmax(ndimage.sum(lab > 0, lab, range(1, n + 1)))
    val = np.where((val < 0) & ~keep, 0.05, val)              # drop floating bits
    air, _ = ndimage.label(np.pad(val >= 0, 1, constant_values=True))
    sealed = (air != air[0, 0, 0])[1:-1, 1:-1, 1:-1] & (val >= 0)
    val = np.where(sealed, -0.05, val)                        # no photo can see a sealed bubble, so fill it
    if a.save_field:
        (a.work / "mesh").mkdir(exist_ok=True)
        np.savez(a.work / "mesh/field.npz", val=val.astype(np.float32), lo=lo, step=step)
    val, loops = remove_false_loops(val, a.pinhole, a.strand)
    lab, n = ndimage.label(val < 0)
    val = np.where((val < 0) & (lab != 1 + np.argmax(ndimage.sum(lab > 0, lab, range(1, n + 1)))), 0.05, val)
    val = np.pad(val, 1, constant_values=1.0)
    v, faces, _, _ = measure.marching_cubes(val, 0.0)
    m = trimesh.Trimesh((v - 1) * step + lo, faces[:, ::-1], process=True)
    if m.volume < 0:
        m.invert()
    m = tidy(m, step * a.simplify)
    m = max(m.split(only_watertight=False), key=lambda p: abs(p.volume))
    filled = np.concatenate([~evaluate(T(p), a.trunc * step)[1].cpu().numpy() for p in np.array_split(m.vertices, 1 + len(m.vertices) // 500000)])
    out = a.work / "mesh"; out.mkdir(exist_ok=True)
    m.export(out / "mesh.ply"); np.save(out / "filled.npy", filled)
    (out / "table.json").write_text(json.dumps(None if plane is None else {"normal": plane[0].tolist(), "offset": plane[1]}))
    area = m.area_faces
    share = float(np.mean(seen_share)) if seen_share else 0.0
    if share < 0.5:
        print("WARNING: the surface is too plain to measure well. Hollows and flat faces are guesses. Add temporary texture, "
              "such as matte scanning spray or speckles, and take the photos again.")
    info = {"share_of_object_measured": round(share, 3), "too_plain": share < 0.5, "closed": bool(m.is_watertight), "triangles": len(m.faces), "through_holes": int((2 - m.euler_number) // 2),
            "false_loops_removed": loops, "filled_share_of_area": round(float(area[filled[m.faces].any(1)].sum() / area.sum()), 3), "table_found": plane is not None,
            "photos_cutting_off_object": sum(not v["inside_frame"] for v in views), "cube_size": float(step),
            "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info)); print(json.dumps(info))


main()
