# Plan: photos to an accurate 3D mesh, with COLMAP as the main method

Written 2026-12-28. Decision: COLMAP is the main method. PGSR is a research-only comparison.

## End goal

You upload ordinary photos of one solid, matte object and type in one real measurement. You get back a 3D mesh that is:

- **Closed**, with real holes (such as a mug's handle gap) kept open
- **The right size** in mm, with its height recorded
- **The object alone**, without the table or background
- **Honest**: areas the photos never showed are marked as filled in, not measured
- **In color**, taken from the photos
- Saved as **GLB and PLY**, usable in your breakage simulation

It runs on Google Colab with free tools. Each stage can be swapped for your own code. The main path uses only parts whose
licenses allow commercial use, so it can become a product.

## How it works

| Stage | What it does | Main tool | Backup or comparison |
|---|---|---|---|
| 1. Photo check | Rejects blurry photos and warns about poor coverage | Our own code | |
| 2. Masks | Separates the object from the background | SAM 2.1 | |
| 3. Cameras | Works out where each photo was taken from | COLMAP with ALIKED + LightGlue | Depth Anything 3 Base |
| 4. Surface | Measures the surface as millions of points | COLMAP dense matching | PGSR (research only) |
| 5. Mesh | Joins the points, removes stray bits, closes gaps | Open3D / PoissonRecon / Manifold | |
| 6. Scale | Sets the real size from your measurement | Our own code | Printed marker (later) |
| 7. Color | Puts the photos' colors on the mesh | Our own code | |

Each stage reads and writes plain files in its own folder. That makes stages replaceable, and lets a run resume from
Google Drive if Colab disconnects.

## Steps

### 1. Prove the tools run on Colab (in progress)
- Finish the install check, then rerun Depth Anything 3 and gsplat with corrected version IDs.
- Test COLMAP's dense matching and ALIKED on a T4.
- **Done when:** every main tool has produced real output on Colab, with versions pinned.

### 2. Build the test bench (on the laptop)
- Three objects of known shape: the mug, an openly licensed figurine, and a box with sharp edges.
- Each one textured and plain, about 60 photos from several heights: 6 test sets.
- Score: mean and 95th-percentile error in mm in both directions, closed or not, holes kept or not, run time, peak GPU
  memory. Report how results were aligned, and scale error separately.
- **Done when:** the scorer gives near-zero error for a perfect copy and the right error for a deliberately damaged one.

### 3. Build the plain version end to end
- Connect all the stages, first on the textured mug, then on all 6 test sets.
- **Done when:** one command goes from photos to a closed, scaled GLB and PLY.

### 4. Score it and compare
- Run COLMAP and PGSR on the same photos. Put every result in one table, failures included.
- **Done when:** we know the error in mm for each object and which stage causes most of it.

### 5. Improve the weakest part
- Likely first: plain surfaces, where matching has little to work with.
- Ideas: AI depth or surface-direction hints for plain areas, better hole filling, and your own methods.
- Keep a change only if the test bench shows it helps.

### 6. Test on real photos
- Photograph a real object that you can measure with calipers, and compare several dimensions.
- **Done when:** real results agree with the calipers about as well as the test bench predicts.

### 7. Finish the deliverables
- Colab notebook: upload photos, enter one measurement, download the mesh
- Test bench and scoring script that work with any method
- Short description of each stage's inputs and outputs
- Photo guide, results table and license list
- A full run from a fresh Colab session

### Later: turning it into a product
- Build COLMAP without SiftGPU, whose license does not cover commercial use.
- Move from Colab to a rented cloud GPU, because Colab sessions can end without warning.
- Add photo guidance and a printed size marker for customers.
- Have a lawyer review the licenses.

## Targets (proposed, not yet tested)

For an object about 100 mm tall. We should adjust these after step 4.

| Measure | Textured | Plain |
|---|---|---|
| Mean error | 0.5 mm or less | 1.5 mm or less |
| 95th-percentile error | 1.5 mm or less | 4 mm or less |
| Closed mesh, real holes kept | Always | Always |
| Time on a T4 | Under 1 hour | Under 1 hour |

## Main risks

| Risk | What we will do |
|---|---|
| Plain objects give COLMAP too little detail | Textured mat for cameras, matte spray for the surface, AI depth hints |
| Closing the mesh also seals real holes | Test bench checks the handle gap on every run |
| Deep interiors and undersides are not visible | Mark as filled in; photograph the object in two positions |
| Colab disconnects | Save each stage to Drive and resume |
| COLMAP is not accurate enough | Build a surface method on gsplat, which allows commercial use |

Out of scope: glass, mirrors, chrome, very thin parts, fur and moving objects. The pipeline should warn about these
where it can.

## Working rules

- One Colab GPU at a time, using your existing compute units. Faster GPUs are allowed. Stop below 200 units; buy nothing.
- Nothing is committed or pushed unless you ask.
- Photos, model weights and results stay out of git.
- Always separate what was measured from what was only read about.
