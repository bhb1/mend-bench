# Mend-Bench

*(The code package and command are named `mendcad`.)*

A benchmark for AI agents. From a 3D scan of a broken part, the agent must:
1. **rebuild the original part as CAD**;
2. **infer how it was loaded**: where it was held, and where and in which direction the force that broke
   it was applied;
3. **design a stronger replacement** that still fits.

By default the agent is told nothing about the loads. It has to work them out from the part's
features and the fracture.

Each benchmark part is a parametric CAD model in two versions:
- **weak**: the design that breaks; its CAD is the ground truth for restoration;
- **strong**: a reference reinforcement; it sets the strength target.

You print the weak version, break it, and scan the pieces. Until the physical scans exist, a
synthetic fracture-and-scan generator stands in for them.

![overview](docs/overview.png)
*Top: weak and strong L-bracket. Bottom: the two synthetic scan fragments the agent receives (random poses).*

## Quick start

Requirements: macOS or Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Running agents also needs
Docker and [Harbor](https://docs.harborframework.com) (tested with 0.28.0); compiling the paper needs
[Tectonic](https://tectonic-typesetting.github.io).

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
scripts/build_tasks.sh bellcrank        # build one evaluation task (~1 minute)
.venv/bin/mendcad baseline --task tasks_gen10/bellcrank-synthetic-s0-infer --name oracle --out runs/oracle --verify
.venv/bin/pytest -q tests               # ~3 minutes, end to end
```

The oracle should score about 1.0 on all three stages. Task building is deterministic: the same seed gives
the same fracture, scans and hidden loads on any machine.

## Reproducing the paper

No step below needs an API key except re-running the agents.

| Step | Command | Time |
|---|---|---|
| Build all 15 evaluation tasks | `scripts/build_tasks.sh` | 15-30 min |
| Re-score the saved agent outputs | `scripts/rescore.sh fable` and `scripts/rescore.sh gpt62astra-codex` | ~1 h |
| Baselines (oracle, no reinforcement, uniform thickening) | `.venv/bin/mendcad baseline --task <task> --name {oracle,no_reinforce,naive_thicken} --out runs_gen10/<part>-<name> --verify` | ~2 min each |
| Tables and the load-inference figure | `.venv/bin/python paper/make_tables.py` | seconds |
| Compile the paper | `cd paper && tectonic main.tex` | ~1 min |
| Re-run an agent (costs API credit) | `cp .env.example .env`, add an OpenRouter key, then `scripts/run_vendor.sh <fable\|gpt> tasks_gen10 <job_name> <spend_cap_usd>` | 15-40 min per part |

What is in the repository:
- `agent_outputs/<agent>/<part>/`: every file each agent submitted (`restored.step`, `reinforced.step`,
  `loads.json`, `diagnosis.json`), plus copies aligned to the part's frame (`*_aligned.step`).
- `docs/dashboard/index.json`: every score in the paper, per agent and part, with sub-scores and cost.
  `docs/dashboard/` is also an interactive 3D viewer of the parts and repairs (open `index.html` through
  a local web server, e.g. `python3 -m http.server -d docs/dashboard`).
- `runs_gen10/`, `runs_physical/`: oracle and baseline scores.
- `Parts/`: the five printed designs (weak and strong STEP files) and their load cases (`*.json`).
- `paper/`: the paper source; `paper/make_tables.py` regenerates every table and the load figure.

Not in the repository (rebuilt by the commands above, or too large): the generated task folders
(`tasks*/`) and Harbor's job folders with full agent transcripts (`jobs/`, about 750 MB).

Agents ran once per part, so re-running one gives different outputs. Re-scoring the saved outputs is
deterministic on a given machine; FEA meshes can differ slightly between platforms (about 3% in
safety factor), so scores computed elsewhere, for example inside the amd64 Docker image, can differ
in the second decimal place.

Score any agent's outputs (`restored.step`, `reinforced.step`, `loads.json`, optional `diagnosis.json`):

```bash
.venv/bin/mendcad verify --hidden tasks_gen10/<task>/tests/hidden --output <agent_output_dir> --logs <log_dir>
```

## Pipeline

```
part generator (weak/strong CAD, interfaces, loads, constraints)
   └─ build-task
        ├─ reference FEA of weak + strong (visible and hidden load cases)
        ├─ scans: synthetic fracture at the FEA hot spot + virtual scan  |  or your physical scans
        └─ Harbor task folder
             ├─ instruction.md, task.toml, environment/ (Dockerfile, inputs/, tools/)   ← agent sees this
             ├─ solution/   (oracle)
             └─ tests/      (verifier + hidden ground truth; uploaded only after the agent finishes)
agent → /app/output/{restored,reinforced}.step
verifier → /logs/verifier/{score.json, reward.json, reward.txt}
```

## Scoring (`src/mendcad/verifier.py`)

| Stage | Gate | Score |
|---|---|---|
| Restore | one valid, watertight solid | 0.5 × IoU vs. weak CAD + 0.5 × interface pass rate |
| Reinforce | valid solid, all interfaces kept, inside envelope, outside keep-outs, ≤ mass cap | mean over visible + hidden load cases of min(1, SF_agent / SF_strong) |
| Load inference | `loads.json` parses, has ≥1 support, ≥1 load and a nonzero force | mean of: supports, contact (rollers), load location, force direction (full marks within 15°, 0 at 60°), magnitude (full within 2×, 0 beyond 4×), fracture consistency |
| Headline | | **mendscore = restore × reinforce** |

Load inference sub-scores:
- **Location matches** award full credit within 5 mm of the true feature, falling to 0 at 20 mm.
  They average recall (every true support or load point was found) and precision (no extra ones),
  so putting supports everywhere doesn't pay.
- **Contact** compares the agent's rollers (faces bearing against a wall or table) with the truth by
  the surface they select on the true part: how much of the true contact area they cover, along the
  same blocked direction, and how much of their area is on the same face. A roller over a whole face
  that includes the true contact patch scores fully. Leaving out a real contact, or adding one where
  there is none, scores 0.
- **Fracture consistency** runs FEA on the true weak part under the agent's inferred load and asks
  whether the crack would start where the part actually broke (full marks within 3 mm, 0 at 10 mm,
  tight enough to tell the two sides of a thin neck apart) *and* run along the same plane (full marks
  within 20°, 0 at 60°).
- **Where a part cracks** is the point of highest *tensile* stress (max principal), the usual
  criterion for a brittle material like PLA. Unlike von Mises it tells the tension side from the
  compression side, so the side that cracked reveals the sign of the force. The synthetic fractures
  are cut there, normal to that stress. Safety factors still use the von Mises hot spot.

The reinforcement is always FEA-checked against the **true** loads, visible and hidden, so a wrong
load guess costs reinforce points as well. `load_inference` is reported alongside the headline
score rather than multiplied into it.

The verifier also reports per-load-case safety factors, whether the part survives every load,
mass efficiency against the strong reference, Chamfer distance overall and in the fracture zone,
and diagnosis accuracy.

Design notes:
- **Alignment.** Agents work from scans in arbitrary poses, so the verifier registers each output
  to the ground truth (a 24-rotation search, then trimmed ICP). For the reinforced part it uses
  whichever of two alignments best preserves the interfaces: the restored part's frame, or an
  independent registration.
- **Interfaces** are checked independently of how the CAD is represented. At each sampled point
  on a ground-truth mating face, the material must sit just inside the surface and empty space
  just outside, within ±0.3 mm. A hole of the wrong size or in the wrong place fails.
- **FEA**: Gmsh tetrahedra with scikit-fem quadratic elements; linear-elastic PLA.
  - Supports and loads are selected **by location**, so they carry over to any aligned geometry.
  - The stress used for scoring is the hot-spot stress: the top 0.5% of element volume, after
    excluding elements near supports and loads. Peak stress at sharp corners depends on mesh
    size, so it is reported but not scored.
  - Wall contact is modelled as a support that blocks movement into the wall only.

## Parts

| Part | Mounting and load (hidden from the agent) | What makes it hard |
|---|---|---|
| `l_bracket` | Wall-bolted L; load hangs from the tip hole | Baseline difficulty: obvious mounting, one obvious load hole |
| `pillow_block` | Bearing pedestal bolted to a table; belt pull 25° below horizontal on the bearing seat | The direction is not the obvious one (straight down only compresses the neck). Which side of the neck cracked gives the sign. Bolt length caps the flange thickness, so thickening alone fails |
| `crank_arm` | Hub on a D-shaft; tangential pull on a cross-pin 18 mm above the arm | Bending plus twist. A vertical load cracks almost the same spot, so the agent must use the crack side or tilt and what the part is for. A height cap over the arm blocks simple thickening |
| `wall_hook` | Backplate screwed at the top; load in the cradle of a J-hook; lower plate bears on the wall | The wall contact makes the part about 3× stronger and changes the crack plane: without it the backplate snaps horizontally, with it the hook arm snaps off. Screwdriver access caps the plate thickness |

![pillow block](docs/pillow_block.png)
![crank arm](docs/crank_arm.png)
![wall hook](docs/wall_hook.png)

### Harder set (`src/mendcad/parts/gen10.py`, tasks in `tasks_gen10/`)

These ten parts make both inference and reinforcement harder:
- **Mass cap:** 1.05× an already efficient reference (the first set uses 1.1×).
- **Hidden cases:** every part also has four hidden load cases, tilted ±15° about two axes.
- **Calibration:** each force is set so the weak part sits at a safety factor of about 1.

| Part | Mounting and load (hidden from the agent) | What makes it hard |
|---|---|---|
| `clevis_bracket` | Base bolted to a table; the pin pulls 55° off vertical, slightly along the pin | 180° symmetric; one ear cracks, and which one gives the side load. Bolt heads cap the base thickness |
| `motor_mount` | Angle bracket; motor on the upright face: weight, a top/bottom couple (motor overhang) and a torque couple | Three simultaneous loads, two of them pure couples. The crack sits beside the lower screws, not at the obvious corner |
| `pipe_saddle` | Saddle screwed to a wall; the pipe pushes off the wall and sideways | 180° symmetric; contact on the wall face; the crack side gives the sideways component |
| `bellcrank` | Fixed pivot; one end pushed, the other end held only along its link (a roller on a hole) | Which arm is loaded and which one is held is the whole puzzle; the held end is a one-direction support |
| `lifting_lug` | Pad eye bolted to a machine; sling 40° off vertical and 15° out of the eye's plane | 180° symmetric; the out-of-plane part decides the crack. Plate thickness at the eye is capped |
| `hinge_leaf` | Frame-side leaf screwed through 3 holes; the upper knuckle is pulled off the frame and down; the far edge bears on the frame | Contact on only part of a face; tears at the top screw. Reinforcement is mostly thickening within a 2.4 mm recess (the easiest to reinforce) |
| `bar_clamp_arm` | Clamped on a 22 mm bar (fixed bore); a slightly offset pad loaded down and forward | A clamped bore as the support. Uniform thickening is close to the reference here |
| `shaft_coupler` | Flange hub on a D-shaft; pure torque through three bolts | A torque, not a force: three tangential loads that cancel. Helical crack near the set-screw |
| `snap_hook` | Snap-fit beam screwed to a panel; the mating part rides down its ramp | A small force (8.5 N) on a thin beam. Flex room and the catch geometry cap the beam |
| `tee_plate` | T-plate on two crossing extrusions; the stem's holes are pushed sideways, the bar's held | 180° symmetric; which leg is held and which loaded only shows in the crack at the inside corner |

Oracle (reference restore, loads and strong part) scores 0.98 to 1.0 on every part. With no
reinforcement, the reinforce score is 0.22–0.62. Uniform thickening up to the mass cap scores 0.34–0.89
on eight parts, and about 1.0 on `hinge_leaf` and `bar_clamp_arm`.

**Fable 5.2 on the harder set** (job `gen10-fable-v2`; $33.76 for all ten):

| Part | Restore | Reinforce | Loads | What went wrong |
|---|---|---|---|---|
| `clevis_bracket` | 1.00 | 1.00 | 0.62 | Read the pin load as a push along the pin; 78° off |
| `motor_mount` | 1.00 | 0.85 | 0.33 | One push along the shaft instead of weight plus two couples |
| `pipe_saddle` | 1.00 | 0 | 0.85 | 0.4 mm too wide (envelope); force 51° off |
| `bellcrank` | 1.00 | 1.00 | 0.83 | Missed the second link (contact) |
| `lifting_lug` | 1.00 | 0 | 0.67 | 1.1 mm³ into the shackle space; force 75° off |
| `hinge_leaf` | 1.00 | 1.00 | 0.54 | Missed the frame contact; force 2.5× too big |
| `bar_clamp_arm` | 1.00 | 1.00 | 0.97 | Force 24° off |
| `shaft_coupler` | 1.00 | 1.00 | 0.37 | Missed the torque: modelled a sideways shaft load |
| `snap_hook` | 0.99 | 0 | 0.67 | Filled the flex space under the beam; force 109° off, 10× too big |
| `tee_plate` | 1.00 | 1.00 | 0.83 | Missed the extrusion contact |

Load inference averages 0.67 here, against about 0.96 on the three printed parts. Restore is solved, and
reinforce still saturates: where Fable kept to the limits, its parts were 1.1–2.4× as strong as the
reference at the same mass, and the score is capped at matching the reference.

**Symmetric parts.** Several parts look the same turned 180°, so registration can't tell which way
round the agent built them. The verifier finds the part's rigid symmetries (`align.self_symmetries`)
and scores the agent's loads in each equivalent pose. It keeps the pose that agrees best with those
loads and uses it for the reinforce FEA too.

![clevis bracket](docs/clevis_bracket.png)
![motor mount](docs/motor_mount.png)
![pipe saddle](docs/pipe_saddle.png)
![bellcrank](docs/bellcrank.png)
![lifting lug](docs/lifting_lug.png)
![hinge leaf](docs/hinge_leaf.png)
![bar clamp arm](docs/bar_clamp_arm.png)
![shaft coupler](docs/shaft_coupler.png)
![snap hook](docs/snap_hook.png)
![tee plate](docs/tee_plate.png)

## Adding a part

Subclass `PartDefinition` in `src/mendcad/parts/` (see `l_bracket.py`), then register it in
`parts/__init__.py`. A part supplies:
1. `build(**params)`, plus `weak_params` and `strong_params`;
2. `interface_faces(solid)`: the faces that must be preserved;
3. `task_spec()`: context text, load cases (visible and hidden), envelope, keep-outs and mass cap;
4. `thickness_params`, for the naive-thickening baseline.

`build-task` warns if FEA says the weak part survives or the strong part fails.

## Physical scans

Put the scanner's files (`.stl`, `.ply`, `.obj`, …, in mm, one per fragment) in a folder. Optionally
add a `break.json` there with the observed crack (`{"origin": [x,y,z], "normal": [nx,ny,nz]}`,
mounted frame), so fracture-zone metrics use the real crack location. Then:

```bash
.venv/bin/mendcad build-task --part l_bracket --variant physical --scan-dir scans/l_bracket_01 --out tasks
```

## Running agents (Harbor)

Each task folder follows the [Harbor](https://docs.harborframework.com) task format:

```bash
harbor run -p tasks/l_bracket-synthetic-s0 -a oracle                       # sanity check
harbor run -p tasks/l_bracket-synthetic-s0 -a claude-code -m anthropic/claude-opus-5-5
```

Task variants:

| Flag | What the agent gets |
|---|---|
| `--load-info infer` (default) | No load information. A minimal description ("an L-shaped bracket; it cracked"), limits stated relative to the part's own features, and no coordinates. The agent must output `loads.json`. |
| `--load-info described` | How the part is installed and loaded, in words, with no coordinates |
| `--load-info coordinates` | Exact load regions and keep-outs in the mounted frame. This leaks hole positions, so use it only with `--oracle-restore`. |
| `--oracle-restore` | The intact CAD, so only the reinforce stage is tested |
| `--no-fea-tool` | No FEA tool |

The keep-out rule is the same for every hole, so the limits don't reveal which hole carried the load.
`tests/` checks that infer-mode tasks contain no load wording or coordinates.

## Running agents in their vendors' harnesses

`scripts/run_vendor.sh` runs Fable 5.2 in Claude Code, GPT-6.2 Astra in Codex or Gemini 4 Neon in Gemini
CLI through OpenRouter, one trial at a time. It starts two watchers: `spend_watch.sh` stops the job at the
spend cap, and `stall_watch.sh` stops a trial that makes no progress for 10 minutes. Both save the agent's
outputs to `jobs/rescued/` first. `scripts/export_multi.py` turns finished trials into the dashboard data
and the `agent_outputs/` collection.

Bulky parts can need 8-10 GB of memory to verify, more than the 6 GB task container; if a trial's
verifier runs out of memory, re-score it natively with `mendcad verify`.

## Safety note

Reinforced parts are checked only by linear FEA under simplified assumptions (solid, isotropic, defect-free
PLA). A design that scores well here is **not** certified for use. Do not print and use agent-designed parts
where failure could hurt someone or damage property.

## Known limitations

- One trial per agent and part; per-part differences of about 0.1 are within run-to-run variation.
- FEA treats prints as solid, isotropic PLA; real prints have sparse infill and are weaker across layers.
- The fractures are synthetic; scans of the physical breaks are not yet used.
- No minimum-wall-thickness or printability check.
