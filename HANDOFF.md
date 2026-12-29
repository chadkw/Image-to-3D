# Handoff: photo_to_3d

Written 29 Dec 2026. Read this first, then `AGENT_PROMPT.md` (the original brief). `PROGRESS.md` is the full log.
Numbers here were measured unless marked otherwise.

## Goal
A Google Colab notebook: upload ordinary photos of one solid object, enter one measurement, download a **closed**,
correctly sized triangle mesh (GLB and PLY) of the object alone, with real holes kept. It may become a commercial product.
The user asked for an MVP first, without extras (Depth Anything 3, ALIKED, PGSR, gsplat).

## Where things stand
- **The MVP notebook works on computer-made photos.** Last full test in a fresh Colab session: textured box, 60 phone-size
  photos, 0.04 mm mean error, 0.10 mm at 95%, size -0.15%, 45 minutes on a T4. Five of six test objects meet their targets.
- **The plain gray test mug fails:** 2.28 mm mean, 13.4 mm at 95%, 17 false holes. Its walls have nothing to match.
- **The first real object failed at the camera step.** It is a Yoda mug with what looks like the same picture on both sides,
  on a plain black mat, in shrunken 768 x 1024 photos. Opposite sides were merged, **and the pipeline reported success.**
- **AI guessing was tried.** TripoSG builds a whole shape from one photo: believable shape, wrong size, no fine detail.
- Nothing is running. No Colab machine is on. Balance: 274.37 units. Code and notes are in the private GitHub repo `chadkw/photo_to_3d`.
- **Color, a merged-sides check and a better table finder were added on 29 Dec.** They work on the laptop but have not run on Colab. See `PROGRESS.md`.

## Next step: combine measurements with the AI guess
**Update: approved and done on the plain mug (0.16 mm mean, no false holes). See `PROGRESS.md`. Then tested unchanged on the box and bust: plain ones improved, textured ones did not, and the plain bust gained a false hole. Work stopped there at the user's request.**

**Then: hole checking.** `p3d/holes.py` and `p3d/reopen.py` work on the laptop but are not switched on. Next: measure `data/bench/sets/holes_*` on Colab. See `PROGRESS.md`.

The user asked whether missing sides could be generated, and put retakes and MVP fixes on hold for that. I proposed the step
below. **They have not said yes yet: they asked for this handoff instead. Confirm with them before starting.**

Test it on the plain test mug, where the true shape is known. It can run mostly on the laptop.
1. Fit each AI shape (move, turn, resize) to the object's outlines in all 60 photos.
2. Keep the guess that fits the outlines and measured points best.
3. Use it only where nothing reliable was measured. Never overwrite good measurements.
4. Join both into one closed mesh, and mark measured, filled and AI-guessed areas separately.
5. Score it. Aim: no false holes and under 1.5 mm mean (the target for plain objects). Check that the five working objects
   do not get worse.

Inputs that already exist:
| What | Where |
|---|---|
| Three AI shapes of the plain mug (y up, no real size) | `outputs/guess_v1/shapes/mugplain_{016,023,036}.ply` |
| Cameras, outlines, measured surface | `outputs/colmap_v2/mug_plain/` (`cameras/`, `masks/`, `surface_masked.npz`) |
| Best current result to beat | `outputs/colmap_v3/mug_plain/` |
| True shape, and the line through the handle hole | `data/bench/truth/mug.ply`, `bench/holes_mug.json` |

Scores of those AI shapes. Sized by height: 2.3 to 2.6 mm mean (truth to result), 6 to 10% too small, one correct hole. With
the size fitted to the truth: 0.3 to 0.9 mm. Some lean by several degrees, which spoils sizing by height. A mug is a
familiar shape, so expect worse on unusual objects.

If hidden sides are still poor, look at TRELLIS. I believe it accepts several photos and its code and model are listed as
MIT, but I have not run it or checked the licenses of its add-ons.

## Known problems, on hold
- Merged sides are now detected and the notebook stops, but they are not repaired. Better photos are the fix.
- `cameras.py --thorough` places more photos (39 of 41, against 23) but gave the merged result above. The notebook does not offer it.
- The notebook was rebuilt after `cameras.py` changed. Its scripts match `p3d/`, but it has not been rerun on Colab since.
- `colab/guess.py` now shrinks meshes and retries downloads, after a cut-off copy lost two shapes. That fix has not been run on Colab.
- Never tested: the upload button, Google Drive permission and the browser download.

## Needed from the user
- Nothing for the mug: new photos and its height (110 mm) are in. See "Second set of the real mug" in `PROGRESS.md`.
- To check accuracy: the width across its rim and how far the handle sticks out.

## The user's rules
- Don't commit or push unless asked. Keep photos, model weights and results out of git.
- Free tools only. Their existing Colab units may be used, on any GPU type. Never buy anything. **Stop Colab work below 200 units.**
- Always shut down Colab machines when a run ends. Use their Colab login only for this project. I said I would not use `colab ssh`.
- List every tool's license and flag any that ban commercial use (`LICENSES.md`).
- Do not read or change their separate breakage simulation project unless asked.
- Never present a guessed interior as measured.
- Use short, plain explanations. Say clearly what was run and measured, and what was only read.
- Keep their personal details out of requests to outside services.

## Files
- `p3d/`: the pipeline, one script per stage. `p3d/README.md` describes what each reads and writes. `guess_shape.py` is the AI experiment.
- `bench/`: test objects, rendering and scoring. `score_all.py` lists all results; `score_guess.py` scores an AI shape;
  `remesh.py` rebuilds a mesh on the laptop without Colab.
- `colab/`: `bench.py` runs test sets, `test_notebook.py` tests the notebook, `guess.py` runs the AI experiment.
  **`photo_to_3d.ipynb` is generated:** edit `make_notebook.py` or `p3d/`, then run `python3 colab/make_notebook.py`.
- `PLAN.md`, `RESULTS.md`, `PHOTO_GUIDE.md`, `LICENSES.md`: plan, scores, photo instructions, licenses.
- `data/` and `outputs/` are ignored by git and exist only on this laptop. Real photos: `data/real_object/`.

## Running things
```
outputs/venv/bin/python bench/score_all.py                      # all scores
outputs/venv/bin/python bench/score_guess.py SHAPE.ply data/bench/truth/mug.ply --height-mm 95
python3 colab/bench.py TAG mug_plain:95                         # run on Colab, saves progress, shuts down
python3 colab/guess.py IN_DIR OUT_DIR                           # AI shapes, about 2 min each on a T4
colab sessions ; colab usage                                    # what is on, and the balance
```
- `outputs/venv` is for the pipeline and scoring. `outputs/venv_guess` has PyTorch (no graphics card) for trying TripoSG code.
- Google allows this account one Colab machine at a time.
- The laptop has 14 GB of memory. Two COLMAP feature runs at once, without thread limits, used it all up.

## Lessons that cost time
- TripoSG needs two workarounds with current diffusers, both in `guess_shape.py`. Its background remover and fast decoder
  restrict commercial use, so they are left out.
- Try the real script on the laptop with tiny random weights before using Colab: `outputs/guess_v1/scripts/real.py`. It has
  hard-coded paths and takes the `scripts` folder as its argument.
- SiftGPU, inside the COLMAP package, is non-commercial. It is off by default; keep it off.
- Bigger matching patches and PGSR did not fix the plain mug. See "Failed or changed" in `PROGRESS.md`.
