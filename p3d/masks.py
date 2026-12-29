"""Stage: outline the object in every photo with SAM 2.1 (Apache-2.0), with no clicking.

The first guess is a box around the matched points that stand above the table (or the middle of the photo if there are
too few). The masks are then combined in 3D into a rough shape, and each photo is asked again using the box around that
shape, until the boxes settle. This stops one photo from picking a different object or just a part.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor
from common import focus_point, load_cameras, table_plane


def project(c, X):
    x = X @ c["R"].T + c["t"]
    uv = x @ c["K"].T
    return uv[:, :2] / uv[:, 2:], x[:, 2]


def rough_shape(cams, masks, f, half, n=72, agree=0.85):
    g = np.linspace(-half, half, n)
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + f
    votes, seen = np.zeros(len(X)), np.zeros(len(X))
    for k, c in cams.items():
        uv, z = project(c, X)
        u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (v >= 0) & (u < c["width"]) & (v < c["height"])
        seen += ok; votes[ok] += masks[k][v[ok], u[ok]]
    return X[(seen > len(cams) / 2) & (votes >= agree * seen)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("--model", default="facebook/sam2.1-hiera-large")
    a = a.parse_args()
    t0, dev = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    out = a.work / "masks"; out.mkdir(exist_ok=True)
    cams = load_cameras(a.work)
    model, proc = Sam2Model.from_pretrained(a.model).to(dev).eval(), Sam2Processor.from_pretrained(a.model)
    img = {k: Image.open(a.work / "cameras/images" / k).convert("RGB") for k in cams}
    emb = {}

    def segment(k, multi, **prompt):
        x = proc(images=img[k], return_tensors="pt", **prompt).to(dev)
        with torch.no_grad():
            if k not in emb:
                emb[k] = [e.cpu() for e in model.get_image_embeddings(x["pixel_values"])]
            x.pop("pixel_values")
            sizes = x.pop("original_sizes")
            y = model(image_embeddings=[e.to(dev) for e in emb[k]], **x, multimask_output=multi)
        m = proc.post_process_masks(y.pred_masks.cpu(), sizes.cpu())[0].numpy()
        return m.reshape(-1, *m.shape[-2:]) > 0, y.iou_scores.cpu().numpy().ravel()

    f = focus_point(cams)
    dist = np.mean([np.linalg.norm(-c["R"].T @ c["t"] - f) for c in cams.values()])
    pts = np.load(a.work / "cameras/points.npy")
    plane = table_plane(pts, cams)

    def box_around(k, X, pad):
        c = cams[k]; uv, _ = project(c, X)
        lo, hi = uv.min(0), uv.max(0); p = pad * (hi - lo).max()
        return [float(b) for b in (*np.maximum(lo - p, 0), *np.minimum(hi + p, [c["width"] - 1, c["height"] - 1]))]

    def down_to_table(X):
        """Add the spots on the table right below X: the object stands there, so a guess must never stop at its head."""
        if plane is None or not len(X):
            return X
        return np.concatenate([X, X - np.outer(X @ plane[0] + plane[1], plane[0])])

    # Matched points standing above the table near the centre belong to the object: a good first guess.
    guess = np.zeros((0, 3))
    if plane is not None:
        q = pts[(pts @ plane[0] + plane[1] > 0.02 * dist) & (np.linalg.norm(pts - f, axis=1) < 0.4 * dist)]
        if len(q) >= 100:
            r = np.linalg.norm(q - np.median(q, 0), axis=1)
            guess = q[r < 2.5 * np.median(r)]
    boxes = {}
    for k, c in cams.items():
        w, h = c["width"], c["height"]
        boxes[k] = box_around(k, down_to_table(guess), 0.06) if len(guess) else [0.15 * w, 0.08 * h, 0.85 * w, 0.92 * h]
    masks, passes, change = {}, 0, 1.0
    while passes < 4 and change > 0.02:
        passes += 1
        masks = {k: segment(k, False, input_boxes=[[boxes[k]]])[0][0] for k in cams}
        # Keep space that most photos call object. Coarse search first, then a closer look.
        X = rough_shape(cams, masks, f, 0.45 * dist, agree=0.75)
        if len(X) < 20:
            raise SystemExit("The photos do not agree on one object. Fill more of the frame with the object, centred.")
        X = rough_shape(cams, masks, (X.min(0) + X.max(0)) / 2, (X.max(0) - X.min(0)).max() * 0.6, agree=0.75)
        new = {k: box_around(k, down_to_table(X), 0.03) for k in cams}
        change = float(np.mean([np.abs(np.subtract(new[k], boxes[k])).max() / max(new[k][2] - new[k][0], new[k][3] - new[k][1]) for k in cams]))
        boxes = new
    # Photos whose outline disagrees with the shape the others agree on.
    odd = []
    for k, c in cams.items():
        uv, _ = project(c, X)
        u = np.clip(uv, 0, [c["width"] - 1, c["height"] - 1]).astype(int)
        if masks[k][u[:, 1], u[:, 0]].mean() < 0.75:  # the rough shape is generous, so allow for that
            odd.append(k)
        Image.fromarray(masks[k].astype(np.uint8) * 255).save(out / (Path(k).stem + ".png"))
    # The object stands on the table, so a shape that stops well above it means the outlines missed a part.
    reaches = None
    if plane is not None:
        h = X @ plane[0] + plane[1]
        reaches = bool(h.min() < 0.1 * (h.max() - h.min()))
        if not reaches:
            print("WARNING: the outlines stop above the table, so part of the object is probably missing.")
    info = {"model": a.model, "reaches_table": reaches, "photos": len(cams), "passes": passes, "first_guess": "points" if len(guess) else "centre", "photos_that_disagree": odd,
            "table_found": plane is not None, "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info)); print(json.dumps(info))


main()
