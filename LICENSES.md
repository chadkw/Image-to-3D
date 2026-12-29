# Licenses

Checked on 29 Dec 2026 from each project's own files. This is not legal advice: have a lawyer review it before selling anything.

## Used by the pipeline

| Tool | Used for | License | Commercial use |
|---|---|---|---|
| COLMAP 4.2.1 (`pycolmap-cuda12`) | Camera positions, distances | BSD for COLMAP itself | Yes, but see "Needs work" |
| SAM 2.1, code and `sam2.1-hiera-large` model | Outlines | Apache 2.0 | Yes |
| transformers 5.24.1 | Runs SAM 2.1 | Apache 2.0 | Yes |
| PyTorch | Runs SAM 2.1 and the mesh stage | BSD-style | Yes |
| NumPy, SciPy, scikit-image | Maths, mesh building | BSD-style | Yes |
| trimesh | Mesh files, scaling | MIT | Yes |
| Manifold 4.0.0 | Mesh tidying | Apache 2.0 | Yes |
| Pillow | Reading photos | MIT-CMU | Yes |
| pillow-heif | Reading iPhone HEIC photos | BSD, but bundles x265 (GPL), libde265 and libheif | See "Needs work" |
| matplotlib | Preview picture in the notebook | matplotlib license (BSD-style) | Yes |

## Needs work before a product

1. **SiftGPU** is inside the COLMAP package. Its license bans commercial use. The pipeline does not call it (`--siftgpu` is off by default), but a product should use a COLMAP build without it.
2. **COLMAP's bundled libraries** need a check when making that build. It contains CHOLMOD, parts of which have stricter licenses than BSD.
3. **pillow-heif** bundles x265, which is GPL. Only reading is needed, so use a build without x265, or convert photos to JPG on the phone.
4. **HEIC and CUDA** also come with their own patent and redistribution terms, which have not been checked.

## Used only for testing, not part of the pipeline

| Tool | License | Note |
|---|---|---|
| PGSR, and the Inria code it builds on | Non-commercial | Research comparison only |
| plyfile | GPL | Installed only for PGSR |
| Blender (`bpy`) | GPL | Makes the test photos |
| Open3D | MIT | Scoring |

Test objects: the mug and box are the project's own; the bust is CC0.

## Looked at and avoided

MoGe's trained model, Depth Anything 3 Large and Giant, and the original 2DGS code ban commercial use. OpenMVS is AGPL.

## Experiment only: AI shape guess (not in the notebook)
- TripoSG, code and trained model: MIT. Its DINOv2 image encoder: Apache 2.0. Commercial use is allowed.
- **Not used, because they restrict commercial use:** its background remover (RMBG-1.4) and its fast decoder (FlashVDM, diso).
- diffusers: Apache 2.0. fast-simplification: MIT.
