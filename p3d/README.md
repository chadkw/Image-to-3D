# Pipeline stages

Each stage is one script. It reads files from a work folder, writes files back, and knows nothing about the other
stages' code. To replace a stage, write the same output files.

| Stage | Script | Reads | Writes |
|---|---|---|---|
| Photos | `photos.py WORK FOLDER` | any folder of photos | `photos/NNN.jpg`, all the same size, `photos.json` |
| Cameras | `cameras.py` | `photos/` | `cameras/images/*` (lens distortion removed), `cameras/cameras.json`, `cameras/points.npy` |
| Masks | `masks.py` | `cameras/` | `masks/NAME.png` (white = object), one per image in `cameras.json` |
| Surface | `surface_colmap.py` or `surface_pgsr.py` | `cameras/`, `masks/` | `surface/NAME.npy`: distance along the viewing axis for every pixel, float32, 0 = unknown |
| Mesh | `mesh.py` | `cameras/`, `masks/`, `surface/` | `mesh/mesh.ply` (closed), `mesh/filled.npy` (per vertex: True = not measured), `mesh/table.json` |
| Scale | `scale.py --height-mm N` | `mesh/` | `final/object.ply`, `final/object.glb`, `final/report.json`, `final/object_measured.ply` (orange = filled in, grey = measured) |
| Color | `color.py` | `cameras/`, `masks/`, `mesh/`, `final/` | the photos' colors in `final/object.glb` (sharp, as a wrapped picture) and `final/object.ply` (closed mesh, one color per point), `final/color.json` |

`viewer.py FILE.glb` makes a web page for looking at a model in a browser. It is not a stage.

`cameras.json` is `{"images": {NAME: {"K": 3x3, "R": 3x3, "t": 3, "width": w, "height": h}}}`. A world point X lands in
the camera at `R X + t`, with x right, y down, z forward. Units are arbitrary until the scale stage. `points.npy` is an
N x 3 array of matched points, used to find the table.
