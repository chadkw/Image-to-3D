# Progress log

Newest state first. "Measured" means I ran it. Dates are 2026.

## Now (29 Dec, 08:15): MVP notebook works on test photos; first real object failed

New here? Start with `HANDOFF.md`.
Goal: a Colab notebook where you upload photos, enter one measurement and download the mesh. Extras (Depth Anything 3,
ALIKED, PGSR, gsplat) are left out for now, at the user's request.
1. Textured mug, photos to mesh on Colab in one go, without SiftGPU, 8192 points (`mvp_v1`): **0.13 / 0.20 mm**, size
   -0.16%, closed, no false holes. Same as with SiftGPU. 42 min on a T4 (cameras 19, surface 20).
   Plain bust, the same way but with 4096 points: **0.36 / 1.35 mm**, size +0.26%, closed, no false holes. Same as before.
   30 min on a T4 (cameras 10, surface 18). So 4096 points stays the default.
2. **Notebook test in a fresh session: passed.** Textured box with photos enlarged to phone size (3000 pixels wide):
   0.03 / 0.08 mm, size -0.12%, closed, no false holes. After a simulated lost machine it continued without repeating the
   finished stages. 59 min on a T4 (cameras 14, surface 41), peak 2.3 GB.
   Not covered, because they need a person: the upload button, Drive permission and the browser download.
3. **Same test with crops capped at 1100 pixels instead of 1600 (`mvp_v2`): passed, and now the default.** 0.04 / 0.10 mm,
   size -0.15%, closed, no false holes. 45 min on a T4 (cameras 13, surface 29), against 59.
4. Photo guide, license list and results table are written.
5. Needs the user: real photos and caliper measurements.

- **Camera step without SiftGPU took 19 min on a T4** (2 processor cores), against about 5 with it; 12 of those were
  matching. Points per photo cut from 8192 to 4096 for later runs. Laptop test, mean / worst position error, all 60 found:

  | Points per photo | Textured mug | Plain bust |
  |---|---|---|
  | 8192 | 0.021 / 0.066 mm | 0.021 / 0.074 mm |
  | 4096 | 0.044 / 0.178 mm | 0.033 / 0.149 mm |
  | 2048 | not tested | 0.070 / 0.289 mm |

  The finished plain bust did not get worse. The textured box with 4096 also stayed at 0.03 to 0.04 mm.
- Google allows only one Colab machine at a time on this account; a second (T4 or L4) was refused.
- The laptop restarted at about 05:00 while nothing was running. Only temporary files were lost. Scoring now uses `outputs/venv`.
- New: `p3d/photos.py` (photo import), `p3d/checkpoint.py` (save and resume), `colab/make_notebook.py` (builds
  `photo_to_3d.ipynb`), `colab/test_notebook.py`. Import, saving and resuming passed on the laptop.
- **Fixed before it could bite:** crops larger than 1600 pixels had their distances put in the wrong place. The test photos
  were too small to show it; phone photos would have.

## Second set of the real mug: camera step passed (29 Dec)
93 original phone photos, mug standing on a book among other book covers, height 110 mm (measured by the user). Photos: `data/real_object_2/`.
- **92 of 92 photos placed, sides not merged, table found**, 6 to 80 degrees up, largest gap around the mug 11 degrees, 129 s on the laptop.
- The table is the book the mug stands on. Under the mug it is about 0.2 mm off and tilted 0.2 degrees.
- One photo was left out: the phone had switched to another lens. `photos.py` now skips photos with a different focal length.
- The rest of the pipeline is waiting for a free Colab machine (`outputs/yoda_v1/`). **No mesh of the real mug yet.**
- iPhone tip: the usual USB photo connection did not list 75 of the photos. Reading the phone's storage directly showed all of them, as HEIC.
- New: `p3d/viewer.py` turns a GLB into one web page that opens in a browser. Tested in Firefox. Not in the notebook yet.

## Color, merged-sides check, table finder (29 Dec, laptop only)
All three are in the pipeline and the notebook. Not run on Colab yet. No Colab units used.
1. **`p3d/color.py` (new last stage)** puts the photos' colors on the mesh, evens out brightness between photos and plays down glare. Results in
   `outputs/color_v1/`. Test: color the textured mug from 50 photos, predict the 10 hidden ones (`bench/score_color.py`). Steps of 0-255:

   | Photos | `object.glb` | `object.ply` | One flat color |
   |---|---|---|---|
   | As rendered | 2.6 | 5.5 | 24.2 |
   | Uneven brightness, tint and a glare spot added to each (finer mesh, 344k triangles) | 3.2 | 4.4 | 24.2 |

   Shape scores did not change (0.13 / 0.20 mm, closed, handle open). 10% of the area was seen by no photo well enough, so its color is a guess.
   About 1 minute on the laptop; the GLB is 36 MB. **Not tested on real photos, or on a glossy object.**
2. **Merged-sides check in `cameras.py`:** flags photos placed within 25 degrees of each other that share under 5% of their points. It flags both bad
   results of the real mug (21 of 134 pairs; 2 of 42) and none of 11 correct sets, whose lowest pair shares 10%. One of those is the real mug
   from one side only (31%). The 5% limit was chosen after seeing these sets. The notebook stops, unless told to continue. It detects the
   problem but does not repair it.
3. **Table finder (`lowest_plane` in `common.py`)**, used when no plane holds 25% of the points: a flat patch with the cameras and the object
   above it and under 6% of points below. Found the mat in the real photos (checked by eye). On 10 test sets with most
   table points removed: within 0.1 degrees and 0.06% of the camera distance. Limits were adjusted on the real photos.
- `final/object_measured.ply` now holds the orange and grey marking. `object.ply` and `object.glb` hold the real colors.
- The notebook's last stages, result page and merged-sides stop were run on the laptop with its own cells.

## Licensing for a product
- **Blocker: every COLMAP result so far used SiftGPU**, whose license bans commercial use. It is now off by default; `--siftgpu` turns it back on.
- **Camera stage without SiftGPU is just as accurate** (laptop, 60 photos each, all found):

  | Object | Mean / worst position error with SiftGPU (Colab) | Without (laptop) | Laptop time |
  |---|---|---|---|
  | Textured mug | 0.024 / 0.071 mm | 0.021 / 0.066 mm | 116 s |
  | Plain bust | 0.024 / 0.093 mm | 0.021 / 0.074 mm | 126 s |

  Uses 3.5 GB of memory with the new cap of 6 threads. My first try had no cap, ran two at once and filled the laptop's
  14 GB. Now the default; being confirmed on Colab.
- A product should use a COLMAP build without SiftGPU in it, not just switched off. COLMAP's bundled libraries still need a
  check (it contains CHOLMOD, parts of which have stricter licenses).
- PGSR is comparison only. Get a lawyer to review the final list.

## First real object: failed at the camera step (29 Dec)
A mug with raised pictures, 41 photos, on a plain black mat. Run on the laptop only; no Colab units used, no mesh made.
- The photos were shrunken copies: 768 x 1024 pixels, 1.4 MB for all of them.
- Default settings placed 23 of 41 photos and found no table. The new `cameras.py --thorough` placed 39.
- **But that result was wrong.** The mug has the same picture on both sides, so opposite views were merged into one side.
  The mat was too plain to show the difference. The pipeline gave no warning: it reported success.
- With false matches blocked by hand, the photos split into groups of 24 and 8: the two sides do not connect.
- A check for merged sides and a better table finder are now built (see "Color, merged-sides check, table finder"). To do: retry with better photos.

## Experiment: joining measurements with the AI guess (29 Dec, laptop only)
Scripts: `p3d/trusted.py`, `p3d/fit_guess.py`, `p3d/join_guess.py`, `bench/score_labels.py`. Results in `outputs/join_v1/`. Not in the notebook.
Rerun: `bash outputs/join_v1/run_join.sh 023` (needs the fit from `fit_guess.py` first).

| Plain mug | Mean / 95% error | False holes | Error held back from the fit, % of height |
|---|---|---|---|
| Before (`colmap_v3`) | 2.28 / 13.37 mm | 17 | - |
| **Joined, shape 023 (picked)** | **0.16 / 0.39 mm** | 0 | 0.432 |
| Joined, shape 036 | 0.38 / 0.99 mm | 0 | 0.437 |
| Joined, shape 016 | 0.52 / 1.26 mm | 0 | 0.638 |

- Shape 023: closed, handle gap open, size -0.37%. 22% of the area measured, 43% set by outlines or table, 35% AI-guessed.
- Textured mug joined with the same AI shape: 0.08 / 0.18 mm (was 0.13 / 0.20), size -0.17%, no false holes. Box and bust not tested: no AI shapes.
- Trusted points: 5 other photos must agree within 0.2% of the distance, and no outline may contradict them. This filter was
  checked against the truth before its settings were chosen.
- **The method was changed after seeing scores:** thin walls linked (they tore: 2 to 21 holes in total before), parts below the table
  lifted, and the pick moved from after fitting (chose 016) to after bending (chose 023). None of these uses the truth, but
  they were tuned on this one mug. 023 and 036 are nearly tied, so the pick itself is not proven.

## Three hole fixes (29 Dec, laptop only)
Results in `outputs/holes_v2/` (`table.py` lists them). **Not switched on in the notebook or in `mesh.py`'s defaults yet.** No Colab used.
1. **`p3d/reopen.py` (new, runs after `masks.py`)** reopens holes SAM painted over, by comparing each spot with what other photos show of
   the table behind it. Cutoffs scale with each photo. Photos (of those showing the hole) where it is open, before -> after:

   | Hole | Textured object | Plain object |
   |---|---|---|
   | 10 mm straight / angled | 1 -> 15 of 19 / 1 -> 5 of 15 | 1 -> 13 of 19 / 0 -> 5 of 15 |
   | 5 mm straight / angled | 0 -> 5 of 6 / 0 -> 2 of 6 | 0 -> 3 of 6 / 0 -> 2 of 6 |
   | 3 mm straight / angled | 0 -> 2 of 4 / 0 -> 2 of 2 | 0 -> 2 of 4 / 0 -> 1 of 2 |
   | 2 mm | none | none |

   Pixels wrongly reopened: 20 (holes, textured), 2318 (holes, plain), 994 (plain box), 75 (plain mug), 36 (plain bust), 0 on the three other
   textured sets. Rebuilt meshes of the plain box, bust and mug did not get worse from this. Cutoffs were adjusted on the two hole sets.
2. **`--outline-slack 1`** (was 2): plain bust 0.36 -> 0.33 mm; all others within 0.03 mm of before (textured box 0.041 -> 0.045).
3. **Too-plain rule in `holes.py`:** unsupported pinholes under 8 cubes are closed and listed as guesses. Plain mug: 8 holes left (old rule 19,
   true 1), 91 spots closed as guesses. Still fails: 2.33 mm mean. Use the AI join for that object.
- **Textured object with holes, all fixes, real outlines, perfect distances: all 7 clearly visible holes stay open** (6 kept, 2 mm flagged; old rule 4).
  A straight line passes cleanly through only 5: some small holes come out narrowed.
- Still open: plain bust keeps 2 false holes in 2 flagged spots (it is not "too plain": 70% measured). Real distances not tested. The
  mesh of the plain object with holes not tested: perfect distances would be unrealistic there.
- Each worker loading all photos ran the laptop out of memory once; workers now share them (about 2 GB).

## Photo-based hole check (29 Dec, laptop only, steps 1-4 of the plan)
New: `p3d/holes.py` (the check), `bench/make_holes.py` (object with 10 through holes of 1-10 mm and 3 dents), `bench/visible_holes.py`
(pass mark), `bench/ideal_set.py`, `bench/try_holes.py`. Results in `outputs/holes_v1/`. **Not switched on in `mesh.py` or `join_guess.py` yet.**
120 photos rendered: `data/bench/sets/holes_{textured,plain}`. No Colab used.
- Pass mark, fixed first: a hole with 9+ see-through pixels in 2+ photos may not be closed. 7 of 10 qualify (all but both 1 mm and the angled 2 mm).
- **Perfect outlines and distances** (outline slack 1 px): all 7 stay open, 6 kept and the straight 2 mm one flagged. The old size rule keeps 4. With
  the current slack of 2 px, both the 2 mm hole (lost before the check) and part of the angled 3 mm hole suffer.
- **Real SAM outlines, perfect distances:** SAM painted over nearly every hole: over half open in only 1 of 19 photos (straight 10 mm) and
  1 of 15 (angled 10 mm), none for smaller ones. The new check still kept or flagged 6; the angled 3 mm hole was lost before it. Old rule: 4.
- **Rule changed after that:** "outlines show the object there" now only flags. It would have pointed to closing real holes.
- Existing results: mug handle kept; false holes in the 3 joined busts closed, errors unchanged. Normal plain bust: 3 false holes left open
  in 2 flagged spots (old rule: 0). Normal plain mug: about 195 left open, flagged, 3.45 mm mean (old rule: 17, 2.28 mm).
- Untested: real COLMAP distances on this object, and the plain version.

## Test of the join on the box and bust, method frozen (29 Dec)
12 new AI shapes from Colab (`outputs/guess_v2/`, T4, about 0.5 units, machine shut down, balance 274.37). Same three views as the
mug. Script checksums in `outputs/join_v2/frozen.sha256`. Joined and scored on the laptop: `outputs/join_v2/` (`table.py` lists all 12).
The photo-only rule picked shape 016 for all four sets.

| Object | Before (`colmap_v3`), mean / 95% | Joined, picked shape | Range of means, all three shapes | False holes (picked) |
|---|---|---|---|---|
| Plain box | 0.46 / 1.20 mm | 0.33 / 0.88 mm | 0.18 - 0.33 | 0 |
| Textured box | 0.04 / 0.10 mm | 0.05 / 0.13 mm | 0.05 - 0.06 | 0 |
| Plain bust | 0.36 / 1.42 mm | 0.25 / 0.82 mm | 0.25 - 0.53 | **1** (was 0) |
| Textured bust | 0.15 / 0.43 mm | 0.15 / 0.47 mm | 0.15 - 0.31 | 0 |

- All 12 are closed. False holes in 3 of the 12: plain bust 016 and 023, textured bust 036.
- The pick was the best of three for both busts and nearly the best (tied) for the textured box, but the worst for the plain box.
- With the wrong AI shape, both busts come out worse than without AI.
- On the busts, AI-guessed areas are off by 0.7 to 2.2 mm on average, against 0.17 mm on the mug: the mug was an easy case.
- `join_guess.py` does not use the false-loop removal that `mesh.py` has. Not fixed: the test was run with the method frozen.

## Experiment: AI guess of the whole shape from one photo (29 Dec)
TripoSG (MIT) on a T4: about 2 min and 6 GB per shape. `p3d/guess_shape.py`, `colab/guess.py`, `bench/score_guess.py`. Not in the notebook.
- 9 shapes made. The copy back was cut off, so 7 were kept (3 plain test mugs, 4 of the real mug). Download now retries; not yet run again.
- **Plain test mug, the one that failed (2.28 / 13.4 mm, 17 false holes):** guesses have the hollow and one handle hole every time.
  Sized by height: about 2.3 to 2.6 mm mean, 5.7 to 9.0 mm p95, 6 to 10% too small. With the size fitted to the truth: 0.3 to 0.9 mm mean.
  A mug is an easy, familiar shape, so expect worse on unusual objects.
- **Real mug:** the overall shape is plausible, with cup, floor and handle. The raised picture is lost and replaced by random bumps.
  Some guesses lean by 4 to 63 degrees. There is no true shape to score against.
- Next idea: fit a guess to the outlines in all photos, then use it only where nothing was measured, marked as guessed.

## Measured so far

**All six test sets with the current steps (`colmap_v3`).** Surfaces measured on Colab, mesh and size rebuilt on the laptop.

| Object | Mean / 95% error | Size error | False holes | Filled in | Meets accuracy target |
|---|---|---|---|---|---|
| Textured box | 0.04 / 0.10 mm | -0.15% | 0 | 26% | Yes |
| Textured mug | 0.13 / 0.20 mm | -0.16% | 0 | 11% | Yes |
| Textured bust | 0.15 / 0.43 mm | +0.17% | 0 | 16% | Yes |
| Plain bust | 0.36 / 1.42 mm | +0.26% | 0 | 47% | Yes |
| Plain box | 0.46 / 1.20 mm | +1.10% | 0 | 98% | Yes |
| Plain mug | 2.28 / 13.37 mm | +0.31% | 17 | 92% | **No** |

All are closed. Each took 23 to 39 minutes on a T4.

**Textured mug, from photos to mesh.** Clean computer-rendered photos, so expect real ones to do worse.

| Run | Mean error, result to truth | 95% within | Closed | Holes (true: 1) | Minutes on a T4 |
|---|---|---|---|---|---|
| `colmap_v1`: whole photos | 0.16 mm | 0.25 mm | No | 1 | 56 |
| `colmap_v2`: photos cropped to the object | 0.14 mm | 0.21 mm | Yes | 2 | 27 |

- Measured areas alone average 0.09 mm in `colmap_v2`. Size error is -0.21%.
- Everything more than 1 mm off is marked as filled in. It is a bump on the mug's inside floor, where few photos can see.
- `colmap_v3` is `colmap_v2` with false loops removed; see `outputs/results.md` for the full table.

**Plain mug so far:** all 60 cameras found, 0.02 mm mean position error. Outlines overlap the truth by 99.3% on average.

**Plain box (`colmap_v2`): the weak case.** 0.99 mm mean, 3.1 mm at 95%, closed, but 97% filled in from outlines, size 3.6%
too small, and 4 false holes. COLMAP measured only the edges. The top bulges because no photo looks along it, and that
bulge throws off the height used for scaling. 39 min on a T4.

**Size now set from measured points near the top (`colmap_v3`, rebuilt on the laptop from the same Colab data).**

| Object | Mean / 95% error before | After | Size error before | After |
|---|---|---|---|---|
| Plain box | 0.99 / 3.11 mm | 0.48 / 1.26 mm | -3.63% | +0.85% |
| Textured mug | 0.14 / 0.21 mm | 0.12 / 0.20 mm | -0.21% | -0.16% |

Its bulging top now stands 1.8 mm above the 40 mm given.

**False holes in the plain box: fixed.** Scattered wrong distances on blank faces dug tunnels. The mesh stage now ignores
a distance unless 70% of its neighbours were measured too (`--support 0.7`). Full detail, rebuilt on the laptop:

| Object | Mean / 95% error | Size error | False holes |
|---|---|---|---|
| Plain box | 0.46 / 1.20 mm (was 0.48 / 1.26) | +1.10% (was +0.85%) | 0 (was 4) |
| Textured mug | 0.13 / 0.20 mm (was 0.12 / 0.20) | -0.16% (same) | 0; handle gap still open |

At 40% support, 2 false holes stayed. Tuned on only these two objects, so check it on the other four.

**Textured box:** 0.04 mm mean, 0.10 mm at 95%, size error -0.15%, closed, no false holes (`colmap_v3`). 26% is filled in;
the underside, which no photo sees, is 24% of a box this shape. The untuned fixes helped here too (`colmap_v2`: 0.06 /
0.12 mm). 36 min on a T4.

**Textured bust (150 mm tall):** 0.15 mm mean, 0.43 mm at 95%, size error +0.17%, closed, no false holes (`colmap_v3`).
Facial detail survives. 16% is filled in: the underside, under the shoulders and chin, and behind an ear. The newer mesh and
size steps made it slightly worse here (`colmap_v2`: 0.14 / 0.43 mm, +0.08%). 24 min on a T4.

**Plain mug (`colmap_v2`, newer mesh steps): misses the target.** 2.31 mm mean, 13.4 mm at 95%, closed, size error +0.30%,
handle gap open, but 25 holes instead of 1. The outside is fine; the inside of the cup is mostly filled with rubble, and
its volume is nearly 4 times the textured mug's. Outlines cannot show a hollow, and COLMAP measured only 24% of the
inside (typical error 0.6 mm). 92% is flagged as filled in. 32 min on a T4.

**Plain bust (`colmap_v4`, 150 mm tall):** 0.36 mm mean, 1.41 mm at 95%, size error +0.26%, closed, but 1 false hole. 47%
filled in. All 60 outlines are good now (98.9% mean overlap). About 26 min on a T4, counting the camera stage from the first try.

**PGSR on the plain mug (`pgsr_v1`): also fails inside the cup.** 1.47 mm mean but 11.2 mm at 95% (COLMAP: 2.28 / 13.4).
The outside is smooth, with a typical error of 0.14 mm, but the inside floor is about 60 mm too high and there is a large
false hole in the wall. Only 13% is flagged as filled in, so most of the wrong surface counts as measured. 115 min and
4.2 GB on a T4, against 32 min and 1.8 GB. So neither method can do a blank hollow object: it needs added texture.

**New "too plain" warning.** The mesh stage now warns when COLMAP measured under half of the object seen in the photos.
Measured share: textured objects 98-100%, plain bust 70%, plain mug 22%, plain box 6%. It cannot catch PGSR's mistakes,
because PGSR gives a distance for nearly every pixel, right or wrong.

**Tried on the plain mug's inside, no good:**

| Idea | Mean error | Holes (true: 1) |
|---|---|---|
| Current settings, full detail | 2.31 mm | 25 |
| Bigger patches, 19 pixels wide instead of 11 (`colmap_v5_bigpatch`), full detail | 4.97 mm | 40 |
| Current settings, coarse mesh | 2.19 mm | 2 |
| Drop distances that land outside the outlines, coarse | 2.17 mm | 2 |
| Same, trusting 2 photos per spot instead of 3, coarse | 2.53 mm | 3 |
| Same, 2 photos and looser neighbour rule, coarse | 5.59 mm | 59 |
| Same, 1 photo and looser neighbour rule, coarse | 4.39 mm | 11 |

Bigger patches measured twice as much of the inside wall (51% against 23%), but the typical error there rose from 0.6 to
1.9 mm, the walls tore, and the surface stage took twice as long. I stopped that test before the plain box. On the blank
inside floor, about half of COLMAP's distances are some 95-104 mm too short: false matches. The textured mug has 99% of
the same floor measured. So the mesh settings are not the problem; real measurements are missing.

**Ideas tried for blank surfaces, on 12 plain-box photos (distance error against the truth)**

| Idea | Mean error |
|---|---|
| Depth Anything 3 Base with known cameras, best size per photo | 2.9 mm |
| Spreading COLMAP's edge distances, flat | 3.8 mm |
| Same, guided by Depth Anything 3's shape | 4.7 mm |
| Same, allowing curves | 6.7 mm (157 mm when also guided) |

None beats the outline mesh (about 1 mm, scored on the mesh rather than per photo). Dropped for now. MoGe was not tried:
its trained model bans commercial use.

**Tests of the parts**

| What | Result |
|---|---|
| Colab checks | COLMAP, SAM 2.1 and the PGSR build work on a T4 |
| Scorer self-test | 6 of 6 pass |
| Mesh stage fed perfect distances | 0.04 mm mean error, closed, handle gap open (a best case, not a pipeline result) |
| Mesh stage fed outlines only | Inside stays solid; 100% flagged as filled in |

## Failed or changed
- **Scorer turned the mug slightly wrong at first** and gave 0.3 mm. It ignored the worst 10% of points, which was the whole
  handle. Fixed: large gaps now count less but are never dropped.
- **Saved mesh was not closed.** A few points nearly touched and merged on loading. Fixed with a tidy step that also cuts
  the mesh from 987,000 triangles to about 95,000. The stage now checks the saved file.
- **Surface stage took 49 min on a T4**, mostly on the tabletop. Cropping photos to the object cut it to 20 min.
- **Plain bust's false hole: fixed.** It was a pinprick where cubes touched only at a corner. The loop finder now counts
  such contacts both ways. Results of the other good sets did not change.
- **False second hole in the mug.** It was a 1 mm stray strand forming a loop. The mesh stage now removes such loops, and
  only touches a spot if that removes one.
- **Plain bust failed: outlines caught only the hair** (52% average overlap with the truth, 27% at worst). Its few matched
  points are on the head, so the first guess left out the shoulders and base. Fixed: the guess now always
  reaches down to the table. On 12 photos each, overlap is now 98.9% for the bust, and 99.3% for the plain box and textured
  mug. New warning when the outlined shape stops above the table; it separates this failure from all five good sets.
- **Plain bust's surface stage then crashed**, because COLMAP skipped at least one photo and the code expected a file for
  each. Skipped photos now count as "nothing measured" and are listed; the stage stops if over a third are skipped.
  Tested on the laptop with a stand-in for COLMAP. The rerun on
  Colab skipped no photos, so the real case has not come up again.
- **Plain mug failed at the surface stage** because Pillow was missing from COLMAP's environment. Fixed; it will resume.
- **Depth Anything 3** installs but needed one more package (`addict`). Added, not rerun yet.
- **gsplat would not finish compiling** in 26 min on a T4 machine (2 processor cores), so I stopped it. It held up the L4 run by
  about 25 min. It is only the backup option; if needed, try a machine with more cores.
- **First Depth Anything 3 and gsplat checks failed** because I swapped their version IDs. Fixed.
- **PGSR trained but gave an empty mesh.** Cause: Open3D 0.20.0's `ScalableTSDFVolume` returns nothing even from perfect
  input; 0.19.0 works. The new PGSR stage uses our own mesh stage instead. Not run yet.
- **ALIKED crashes in the ready-made pycolmap package.** Using SIFT for now. On a GPU that means SiftGPU, which is not
  licensed for commercial use; `cameras.py --cpu` uses the commercial-friendly VLFeat version instead.
- **First version of the masks picked single glaze patches.** Now guided by the matched 3D points.

## Needs the user
- Original full-size photos of the mug, or new ones on newspaper (see "First real object"). Measure its height again: 7 inches
  looks too tall for its shape.
- Run `colab/photo_to_3d.ipynb` in a browser. This also checks the upload button, Drive permission and the download.
- Nothing else is running. No Colab machine is on.

## Test objects
| Object | Source | License |
|---|---|---|
| Mug | `test_objects/mug.ply`, already in this repo | Yours |
| Box, 100 x 60 x 40 mm | Made by `bench/make_objects.py` | Yours |
| Bust, scaled to 150 mm | "marble_bust_01" by Rico Cilliers, polyhaven.com | CC0 |
