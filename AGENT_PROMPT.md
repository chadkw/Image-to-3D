# Task: build a general photo-to-3D pipeline that runs on Google Colab

## Goal
Turn a set of ordinary 2D photos of one object into a clean, closed, correctly scaled 3D mesh. It should work on most
solid, matte objects, not just one category. Aim for the best accuracy you can get with free tools.

I also want to explore my own reconstruction ideas, so each stage must be easy to swap out.

## This repo
This is a separate repo for testing. Do all your work here. Everything you need to start is in it.

The meshes may later feed another project of mine that simulates brittle objects breaking. That only affects the output:
a closed triangle mesh of the object alone, as GLB and PLY, with its real height known in mm. Point clouds and splats
don't work there. Don't read from or change that project unless I ask.

## Suggested starting point
This comes from a quick literature search. Nothing here has been run yet, so check it and change it if you find
something better.

1. **Mask the object:** SAM 2 or similar.
2. **Find the cameras:** COLMAP, with a feed-forward model such as Depth Anything 3 (arXiv 2511.10647) as the fallback
   for plain objects or few photos.
3. **Build the surface:** PGSR (https://github.com/zju3dv/pgsr), which takes COLMAP-format input. Its authors report
   about 1 hour on one GPU. The DepthGS paper lists it at about 0.53 mm mean error on the DTU benchmark.
4. **Make the mesh:** extract it, keep only the object, close small holes, and export GLB and PLY.
5. **Set the scale:** from one real measurement I provide, since photos alone don't give size.

Get this plain version working end to end before improving it. Ideas to try afterwards:
- AI depth or surface-normal guidance for plain areas
- Reflection-aware methods for shiny objects, such as GS-2DGS (CVPR 2025) or Ref-DGS (arXiv 2603.07664)
- Newer PGSR-style methods: DepthGS (arXiv 2611.13628), PCAsplat (arXiv 2610.11011)

Avoid generators that invent unseen parts (Hunyuan3D, TRELLIS.2) as the main method. I need measured shape, not
plausible shape.

## Test bench: build this first
Render photos of objects whose exact shape is known, so error can be measured in mm. Use at least three:
- **A hollow mug with a handle:** `test_objects/mug.ply`, already here, in metres.
- **A solid, detailed figurine** under an open license. Record its source and license.
- **A box-like object** with flat faces and sharp edges.

Give them realistic surface texture, and also test a plain, untextured version. Render about 60 views from several
heights.

Score each result against the true shape and report:
- Mean and 95th-percentile surface error in mm, in both directions (result to truth, and truth to result)
- Whether the mesh is closed, and whether holes such as the mug's handle gap survived
- Run time and peak GPU memory

Say how you aligned the result before scoring. Report scale error separately if you fitted the scale.

## What to deliver
1. A Colab notebook that runs from top to bottom: upload photos, enter one measurement, download the mesh.
2. The test bench and scoring script, usable with any method.
3. One small, documented interface per stage (masks, cameras, surface, mesh), so I can replace a stage with my own code.
4. A short guide to taking good photos.
5. A results table for all test objects, failures included.

## Limits
- **Colab:** aim for the free tier, usually a T4 with about 15 GB of usable memory. Limits change and sessions can end
  early, so save progress to Drive and allow resuming. Tell me if something needs a paid tier.
- **My laptop:** 22 processor threads, 14 GB of memory, no working NVIDIA card. Fine for rendering and scoring.
- **Cost:** free tools only. Ask before using anything paid.
- **Licenses:** list the license of every tool and model you use, and flag any that ban commercial use. This may become
  a product.
- **Git:** don't commit or push unless I ask. Keep photos, model weights and results out of git.

## Known hard cases
Glass, mirrors, chrome, very thin parts, fur and moving objects are out of scope. Detect or document these failures
instead of hiding them. Photos can't show the inside of a closed object, so never present a guessed interior as measured.

## How to work with me
- Use short, plain explanations with little jargon.
- Say clearly what you ran and measured, and what you only read about.
- If you can't run Colab yourself, give me exact steps and tell me which outputs to send back.
- Pin software versions, and test the notebook from a fresh session if you can.

Start by checking that the suggested tools still install and run on Colab. Then send me a short plan with any changes you
recommend before building the full pipeline.
