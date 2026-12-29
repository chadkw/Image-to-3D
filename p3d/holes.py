"""Decide, from the photos, which holes in a shape are real. Used instead of closing holes by size alone.

check_holes() takes the block of cubes a mesh is made from (negative = solid) and looks at every hole through it:
  keep   background is seen through it in two photos, or trusted points line its walls
  close  trusted points run across its mouth
  close  no evidence, but the area was only AI-guessed: reported as a guess
  close  no evidence, on an object too plain to measure, and narrow: reported as a guess
  flag   no evidence, or only outlines that say "object": left open, and reported so a person can check
Thin strands that make a loop are judged the same way: cut only if the photos do not need them.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
from trusted import look, project

TOUCH = ndimage.generate_binary_structure(3, 3)


def tunnels(solid):
    """Loop count with cubes touching only at an edge or corner taken as apart, then as joined."""
    return np.array([1 - measure.euler_number(solid, connectivity=c) for c in (1, 3)])


def change(before, after):
    return tunnels(np.pad(before, 1)) - tunnels(np.pad(after, 1))


class Evidence:
    def __init__(self, lo, step, views, P, N):
        self.lo, self.step, self.V, self.N, self.tree = np.asarray(lo), step, views, N, cKDTree(P)
        self.P = P

    def outlines(self, X):
        """For each photo and point: pixels outside the outline (negative = on the object)."""
        s = np.stack([look(v["sd"], v, project(v, X)[0]) for v in self.V])
        return np.nan_to_num(s, nan=0.0)

    def clear(self, X, solid):
        """For each photo and point: does the line of sight through the point miss everything solid?"""
        hi = self.lo + self.step * np.array(solid.shape); out = []
        for v in self.V:
            d = X - v["C"]; d /= np.linalg.norm(d, axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (self.lo - v["C"]) / d, (hi - v["C"]) / d
            t0, t1 = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            t = t0.min() + np.arange(0, max(t1.max() - t0.min(), self.step), self.step)
            i = np.round((v["C"] + d[:, None] * t[None, :, None] - self.lo) / self.step).astype(np.int32)
            ok = ((i >= 0) & (i < solid.shape)).all(-1); i[~ok] = 0
            out.append(~(solid[i[..., 0], i[..., 1], i[..., 2]] & ok).any(1))
        return np.stack(out)

    def touching(self, X, centre, sign):
        """Share of points X with a trusted point beside them that faces the centre (sign 1) or away from it (-1)."""
        if not len(X):
            return 0.0
        d, i = self.tree.query(X, k=6, distance_upper_bound=1.8 * self.step)
        ok = np.isfinite(d); i = np.where(ok, i, 0)
        to = centre - X; to /= np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
        return float((ok & (sign * (self.N[i] * to[:, None]).sum(-1) > 0.4)).any(1).mean())


def sample(X, k, rng):
    return X if len(X) <= k else X[rng.choice(len(X), k, replace=False)]


def judge_hole(ev, before, spot, corner, solid, ai, rng, guess_shut=False):
    """before, spot: a window of the block; corner: its first index; solid: the whole block."""
    at = lambda m: ev.lo + ev.step * (np.argwhere(m) + corner)
    X = at(spot); centre = X.mean(0)
    empty = np.zeros(spot.shape, bool)
    empty[spot] = (ev.outlines(X) > 1).sum(0) >= 2
    grown = ndimage.binary_dilation(spot)
    lined, across = ev.touching(sample(at(grown & before), 400, rng), centre, 1), ev.touching(sample(at(grown & ~before & ~spot), 400, rng), centre, -1)
    S = sample(X, 60, rng)
    through = ev.clear(S, solid) & (ev.outlines(S) < -2)
    blocked = int((through.sum(1) >= 2).sum())
    facts = {"seen_background": bool(empty.any() and change(before, before | (spot & ~empty)).max() <= 0), "walls_measured": round(lined, 2),
             "mouth_measured": round(across, 2), "photos_seeing_object_there": blocked, "ai_guessed": ai}
    if facts["seen_background"]:
        return "keep", "photos show background through it", facts
    if lined >= 0.5 and lined > across:
        return "keep", "measured points line its walls", facts
    if across >= 0.5:
        return "close", "a measured surface runs across it", facts
    if blocked >= 2:  # never enough to close it: the outline step paints over small holes, even 10 mm ones
        return "flag", "outlines show the object there, but outlines often miss holes", facts
    if ai:
        return "close", "no evidence, in an AI-guessed area", facts
    if guess_shut:
        return "close", "no evidence, a pinhole on an object too plain to measure: a guess", facts
    return "flag", "no evidence either way", facts


def judge_strand(ev, spot, corner, solid, ai, rng):
    X = ev.lo + ev.step * (np.argwhere(spot) + corner)
    S = sample(X, 60, rng)
    near = float(np.isfinite(ev.tree.query(S, distance_upper_bound=1.8 * ev.step)[0]).mean())
    rest = solid.copy(); w = tuple(slice(c, c + s) for c, s in zip(corner, spot.shape)); rest[w] &= ~spot
    needed = int(((ev.clear(S, rest) & (ev.outlines(S) < -2)).sum(1) >= 2).sum())
    facts = {"measured": round(near, 2), "photos_needing_it": needed, "ai_guessed": ai}
    if needed >= 2 or near >= 0.5:
        return "keep", "photos or measured points need it", facts
    return "cut", "no photo or measured point needs it", facts


def check_holes(val, lo, step, views, P, N, ai=None, too_plain=False, pinhole=8, strand=4, widths=(3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 90), log=None):
    """ai: block of the same size, True where the shape was only AI-guessed. too_plain: mesh.py's warning that under half of
    the object could be measured; noise then riddles it with pinholes, so those narrower than `pinhole` cubes are closed
    when nothing supports them, and listed as guesses. Returns the new block and a report."""
    edt, rng = ndimage.distance_transform_edt, np.random.default_rng(0)
    ev, out, report = Evidence(lo, step, views, P, N), val.copy(), []
    tiny = 0.05 * float(np.abs(val).max())
    is_ai = lambda box, m: bool(ai is not None and ai[box][m].mean() > 0.5)
    def record(what, width, box, spot, d, loops):
        c = lo + step * (np.argwhere(spot).mean(0) + [b.start for b in box])
        report.append({"what": what, "decision": d[0], "why": d[1], "loops": int(loops.max()), "width_cubes": width, "position": c.tolist(), **d[2]})
    def spots(part, width):
        r = width / 2; p = int(np.ceil(r)) + 1
        q = np.pad(part, p)
        s = ((edt(edt(~q) <= r) > r) & ~q)[p:-p, p:-p, p:-p]
        lab, _ = ndimage.label(s, TOUCH)
        for i, b in enumerate(ndimage.find_objects(lab), 1):
            yield tuple(slice(max(0, x.start - 2), min(n, x.stop + 2)) for x, n in zip(b, part.shape)), lab, i
    solid = out < 0
    if strand:
        r = strand / 2; p = int(np.ceil(r)) + 1
        q = np.pad(solid, p); s = ((edt(edt(q) <= r) > r) & q)[p:-p, p:-p, p:-p]   # solid parts thinner than `strand`
        lab, _ = ndimage.label(s, TOUCH)
        for i, b in enumerate(ndimage.find_objects(lab), 1):
            box = tuple(slice(max(0, x.start - 2), x.stop + 2) for x in b)
            spot = lab[box] == i; g = change(solid[box], solid[box] & ~spot)
            if g.max() > 0 and g.min() >= 0:
                d = judge_strand(ev, spot, [x.start for x in box], solid, is_ai(box, spot), rng)
                record("strand", strand, box, spot, d, g)
                if d[0] == "cut":
                    out[box] = np.where(spot, tiny, out[box]); solid[box] &= ~spot
        lab, _ = ndimage.label(solid); keep = lab == np.bincount(lab.ravel())[1:].argmax() + 1
        out[solid & ~keep] = tiny; solid = keep
    # Once judged, a hole is plugged in `work` only, so that wider passes do not meet it again.
    work = solid.copy()
    for width in widths:
        work = ndimage.binary_fill_holes(work)     # a sealed pocket would cancel out a hole in the count
        if tunnels(np.pad(work, 1)).max() <= 0:
            break
        for box, lab, i in spots(work, width):
            spot, before = (lab[box] == i) & ~work[box], work[box].copy()
            g = change(before, before | spot)
            if g.max() > 0 and g.min() >= 0:
                d = judge_hole(ev, before, spot, [x.start for x in box], out < 0, is_ai(box, spot), rng, too_plain and width <= pinhole)
                record("hole", width, box, spot, d, g)
                if d[0] == "close":
                    out[box] = np.where(spot, -tiny, out[box])
                work[box] |= spot
    left = tunnels(np.pad(ndimage.binary_fill_holes(work), 1))
    return out, {"items": report, "not_examined": int(max(left.max(), 0))}
