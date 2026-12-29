"""EXPERIMENT: let an AI model guess a whole object from ONE photo. The result is a guess, never a measurement.

python guess_shape.py IN_DIR OUT_DIR --triposg PATH_TO_TRIPOSG_CODE

IN_DIR holds NAME.png pictures. With an alpha channel, that is the outline. Without one, boxes.json must give
{"NAME": [x0, y0, x1, y1]} and SAM 2.1 draws the outline.
Writes OUT_DIR/NAME.ply (vertical = y, no real size), NAME_input.png (what the model saw) and info.json.

Model: TripoSG, code and weights MIT, image encoder DINOv2 Apache-2.0. Left out on purpose because they restrict
commercial use: its background remover (RMBG-1.4) and its fast decoder (FlashVDM, diso).
"""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np, torch, trimesh
from PIL import Image

REVISION = "2c1c516d22d58db486a058d98d31bb6177344e06"


def outline(todo, boxes):
    from transformers import Sam2Model, Sam2Processor
    n = "facebook/sam2.1-hiera-large"
    model, proc = Sam2Model.from_pretrained(n).to("cuda").eval(), Sam2Processor.from_pretrained(n)
    out = {}
    for k, im in todo.items():
        x = proc(images=im, input_boxes=[[boxes[k]]], return_tensors="pt").to("cuda")
        with torch.no_grad():
            y = model(**x, multimask_output=False)
        out[k] = proc.post_process_masks(y.pred_masks.cpu(), x["original_sizes"].cpu())[0].numpy().reshape(im.size[::-1]) > 0
    return out


def framed(im, m):
    """The object alone on white, centred in a square with a 10% margin, as the model was trained on."""
    a = np.where(m[..., None], np.asarray(im), 255).astype(np.uint8)
    v, u = np.where(m)
    a = Image.fromarray(a[v.min():v.max() + 1, u.min():u.max() + 1])
    s = int(max(a.size) * 1.2)
    sq = Image.new("RGB", (s, s), "white"); sq.paste(a, ((s - a.width) // 2, (s - a.height) // 2))
    return sq


def main():
    p = argparse.ArgumentParser(); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--triposg", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=50)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    ims, masks, todo = {}, {}, {}
    for f in sorted(a.src.glob("*.png")):
        im = Image.open(f); ims[f.stem] = im.convert("RGB")
        if im.mode == "RGBA":
            masks[f.stem] = np.asarray(im)[..., 3] > 127
        else:
            todo[f.stem] = ims[f.stem]
    if todo:
        masks.update(outline(todo, json.loads((a.src / "boxes.json").read_text())))
        gc.collect(); torch.cuda.empty_cache()
    seen = {k: framed(ims[k], masks[k]) for k in ims}
    for k, im in seen.items():
        im.resize((512, 512)).save(a.out / f"{k}_input.png")
    print("== outlines ready", flush=True)

    sys.path.insert(0, a.triposg)
    from huggingface_hub import snapshot_download
    import diffusers.models.normalization as norm
    if not hasattr(norm, "LayerNorm"):  # newer diffusers dropped this other name for the PyTorch layer
        norm.LayerNorm = torch.nn.LayerNorm
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    import triposg.schedulers.scheduling_rectified_flow  # diffusers only loads parts that are already imported
    w = snapshot_download("VAST-AI/TripoSG", revision=REVISION)
    pipe = TripoSGPipeline.from_pretrained(w, torch_dtype=torch.float16).to("cuda", torch.float16)
    print("== model loaded", flush=True)
    info = {}
    for k, im in seen.items():
        t = time.time(); torch.cuda.reset_peak_memory_stats()
        try:
            v, f = pipe(image=im, generator=torch.Generator(device="cuda").manual_seed(a.seed),
                        num_inference_steps=a.steps, guidance_scale=7.0).samples[0]
            m = trimesh.Trimesh(np.asarray(v, np.float32), np.ascontiguousarray(f))
            m.update_faces(m.nondegenerate_faces()); m.remove_unreferenced_vertices()
            if m.volume < 0:  # it comes out inside-out
                m.invert()
            if len(m.faces) > 300000:  # millions of triangles add size, not detail
                m = m.simplify_quadric_decimation(face_count=300000)
            m.export(a.out / f"{k}.ply")
            info[k] = {"seconds": round(time.time() - t), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                       "closed": bool(m.is_watertight), "faces": len(m.faces), "size": m.extents.round(3).tolist()}
        except Exception as e:
            info[k] = {"error": repr(e)[:400]}
        print("==", k, json.dumps(info[k]), flush=True)
        (a.out / "info.json").write_text(json.dumps(info, indent=1))
    print("== ALL DONE", flush=True)


main()
