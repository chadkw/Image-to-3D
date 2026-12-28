# photo_to_3d

Turn ordinary photos of one object into a clean, closed, correctly sized 3D mesh, using Google Colab.

Status: not started. The full brief for whoever (or whichever agent) builds it is in [AGENT_PROMPT.md](AGENT_PROMPT.md).

- `test_objects/mug.ply`: a made-up mug of known shape, in metres (95 mm tall, 40 mm outer radius, 4 mm walls, one handle).
  Use it to measure reconstruction error.
- `data/` and `outputs/` are for photos and results. Git ignores both.
