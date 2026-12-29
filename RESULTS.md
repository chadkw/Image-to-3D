# Results

Measured on 28 and 29 Dec 2026 with 60 **computer-made** photos per object, 1600 x 1200 pixels unless noted. The first real
object, a mug on a plain mat, failed before a mesh was made: see `PROGRESS.md`.

| Object | Mean error | 95% within | Size error | Closed | False holes | Filled in | Minutes on a T4 | Meets accuracy target |
|---|---|---|---|---|---|---|---|---|
| Textured box, 100 x 60 x 40 mm | 0.04 mm | 0.10 mm | -0.15% | Yes | 0 | 26% | 45 (d) | Yes |
| Textured mug, 95 mm tall | 0.13 mm | 0.20 mm | -0.16% | Yes | 0 | 11% | 42 (b) | Yes |
| Textured bust, 150 mm tall | 0.15 mm | 0.43 mm | +0.17% | Yes | 0 | 16% | 23 (a) | Yes |
| Plain bust, 150 mm tall | 0.36 mm | 1.35 mm | +0.26% | Yes | 0 | 47% | 30 (c) | Yes |
| Plain box, 100 x 60 x 40 mm | 0.46 mm | 1.20 mm | +1.10% | Yes | 0 | 98% | 39 (a) | Yes |
| **Plain mug, 95 mm tall** | **2.28 mm** | **13.37 mm** | +0.31% | Yes | **17** | 92% | 32 (a) | **No** |

Targets: textured objects 0.5 mm mean and 1.5 mm at 95%; plain objects 1.5 mm and 4 mm. Peak GPU memory was under 2 GB for all six.

How each was made:
- (a) Camera positions found with SiftGPU, which is now switched off. Mesh and size rebuilt on a laptop with the final code.
- (b) Final code in one go on Colab, without SiftGPU, 8192 points per photo.
- (c) The same with 4096 points per photo, which is now the default.
- (d) The finished notebook in a fresh Colab session, with the same photos enlarged to phone size, 3000 pixels wide.

**The plain mug fails** because photos of a blank surface hold too little to measure. The inside of the cup came out mostly
as rubble. The pipeline warns when an object is this plain. PGSR, a research method whose license bans commercial use, was
tried on the same mug: 1.47 mm mean, 11.23 mm at 95%, 1 false hole, 115 minutes. It also got the inside floor wrong, by about 60 mm.

## How errors are measured

- "Mean error" is the average distance from points spread over our mesh to the true surface. "95% within" is the same for all but
  the worst 5%. The other direction, truth to result, is in `outputs/results.md`.
- Before measuring, the mesh is turned and moved to fit the true shape as well as possible. It is never resized.
- Size error is reported separately: how much larger (+) or smaller (-) the mesh is than the true object.
- "Filled in" is the share of the surface that no photo measured, such as the underside.
- Score any mesh yourself: `python bench/score.py result.ply truth.ply`
