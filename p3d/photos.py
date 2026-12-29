"""Stage 0: copy photos into WORK/photos in a form the other stages can use.

python p3d/photos.py WORK FOLDER_WITH_PHOTOS [--max-side 2400]

Reads JPG, PNG, WebP and iPhone HEIC. Portrait photos are turned on their side, because every photo must have the same
width and height; this does not affect the 3D result. Camera details (such as focal length) are kept, location is not.
"""
import argparse, json, shutil
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

KINDS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
KEEP = {0x829A, 0x829D, 0x8827, 0x920A, 0xA405}  # exposure, aperture, ISO, focal length, focal length in 35 mm


def main():
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path); a.add_argument("source", type=Path); a.add_argument("--max-side", type=int, default=2400)
    a = a.parse_args()
    files = sorted(p for p in a.source.rglob("*") if p.suffix.lower() in KINDS and not p.name.startswith("."))
    if any(p.suffix.lower() in (".heic", ".heif") for p in files):
        import pillow_heif
        pillow_heif.register_heif_opener()
    out = a.work / "photos"; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    done, unreadable = {}, []
    for i, p in enumerate(files):
        try:
            im = Image.open(p); old = im.getexif(); im = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as e:
            unreadable.append(f"{p.name}: {type(e).__name__}"); continue
        if im.height > im.width:
            im = im.rotate(90, expand=True)
        if max(im.size) > a.max_side:
            im = im.resize((a.max_side, round(im.height * a.max_side / im.width)), Image.LANCZOS)
        ex = Image.Exif()
        for t in (0x010F, 0x0110):  # camera maker and model
            if t in old:
                ex[t] = old[t]
        ex.get_ifd(0x8769).update({t: v for t, v in old.get_ifd(0x8769).items() if t in KEEP})
        name = f"{i:03d}.jpg"; im.save(out / name, quality=96, exif=ex); done[name] = ((im.size, round(float(old.get_ifd(0x8769).get(0x920A) or 0), 1)), p.name)
    # One lens and one zoom setting are assumed, so photos of another size or focal length would only do harm. Phones switch
    # lenses by themselves when they get close.
    skipped = []
    if done:
        size = Counter(s for s, _ in done.values()).most_common(1)[0][0]
        for n, (s, orig) in done.items():
            if s != size:
                (out / n).unlink(); skipped.append(orig)
    left = len(done) - len(skipped)
    info = {"photos": left, "size": list(size[0]) if done else None, "skipped_other_size_or_lens": skipped, "unreadable": unreadable}
    (a.work / "photos.json").write_text(json.dumps(info)); print(json.dumps(info))
    if left < 20:
        raise SystemExit(f"Only {left} usable photos. Take at least 20; about 60 is best. Use one camera and one zoom setting.")


main()
