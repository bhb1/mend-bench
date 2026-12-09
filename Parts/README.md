# Printed benchmark parts

Each part is a weak/strong pair of STEP files plus a spec (`<name>.json`) that says, in the STEP
files' own coordinates (mm, N), how the part is held and loaded. `src/mendcad/parts/step_part.py`
documents every field.

| Spec | Part | How it is held and loaded (the ground truth) | FEA: weak fails at | strong fails at |
|---|---|---|---|---|
| `bracket.json` (`phys_bracket`) | L shelf bracket | Vertical leg (x = 0..5) screwed to a wall through its 4 holes; lower part of its back face bears on the wall; downward load on the outer half of the top face (x = 30..50, z = 0) | ~250 N | ~980 N |
| `hook.json` (`phys_hook`) | J wall hook | Plate screwed to a wall (the z = 0 face) through its 2 holes, +Y up; lower part of the plate bears on the wall; a weight hangs in the bottom of the curl, pulling -Y | ~100 N | ~250 N |
| `flange.json` (`phys_flange`) | Flanged hub | Flange bolted down through its 5 holes, its face (y = 0) on the plate; a long shaft in the bore used as a lever, pushed sideways (+X) at `height_mm` (200 mm) above the mounting face. The shaft bears on the far end of the bore (+X) and the near end (-X) | ~440 N at the lever (750 N at 120 mm, 220 N at 400 mm) | ~670 N at the lever |

FEA uses PLA with a 40 MPa allowable stress and treats the print as solid and isotropic. Real prints
are weaker across layers, so expect breaks below these numbers, especially if a layer line runs
across the predicted crack.

## Breaking a part

1. Hold and load it **exactly as the spec says**. The spec is the ground truth that agents are
   scored against, so the break test has to reproduce it. If you change the setup, change the spec
   (or tell Claude what you did).
2. Apply the load gradually and record the force when it breaks (hanging weights, a luggage scale,
   or a force gauge). Put it in `load_case.force`, keeping the direction. For the flange, record the
   hand force on the lever and how far up the shaft you pushed, in `lever.force_N` and
   `lever.height_mm`; the bore forces are worked out from those. Magnitude is graded within 2x, so a
   rough number is fine.
3. Note where it cracked. Hold the pieces together in the STEP orientation and estimate a point on
   the crack and the direction perpendicular to the crack surface.

## Scanning

- One file per piece (`.stl`, `.ply`, `.obj`, ...) in **millimetres**, any pose, in a folder such
  as `Parts/scans/bracket_01/`.
- Add `break.json` in that folder: `{"origin": [x, y, z], "normal": [nx, ny, nz]}` in the STEP
  frame. Within a few mm and 10-15 degrees is fine. Without it, the verifier uses the FEA crack
  prediction instead.

Then build the task from the scans:

```bash
.venv/bin/mendcad build-task --part phys_bracket --variant physical --scan-dir Parts/scans/bracket_01 --out tasks_physical
```

## Useful commands

```bash
.venv/bin/mendcad describe-step Parts/PART1_Bracket_WEAK.step   # holes (H#) and flat faces (P#) with coordinates
.venv/bin/mendcad check-part phys_bracket                       # validate the spec, FEA weak/strong, predicted crack
.venv/bin/mendcad build-task --part phys_bracket --variant synthetic --out tasks_physical   # test task before breaking
```
