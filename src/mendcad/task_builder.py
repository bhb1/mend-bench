"""Build a Harbor-format task folder for one part.

    <task>/
      instruction.md                 shown to the agent
      task.toml                      Harbor config
      environment/Dockerfile         agent container (CadQuery, trimesh, Gmsh, scikit-fem)
      environment/inputs/            scans + context/load/constraints (copied to /app/inputs)
      environment/tools/             render + optional FEA tool (copied to /app/tools)
      solution/                      oracle: weak.step as restored, strong.step as reinforced
      tests/test.sh                  verifier entrypoint (uploaded only after the agent finishes)
      tests/hidden/                  ground truth: weak/strong STEP, full spec, interfaces, reference FEA
      tests/lib/mendcad/             verifier code

The agent never sees tests/ or solution/. Part generators (which encode the
ground-truth parameters) are never copied into the agent environment.
"""

from __future__ import annotations

import json
import shutil
import textwrap
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .fea import run_fea_cases
from .fracture import ScanConfig, fracture, scan_fragments, write_ply
from .geometry import export_step, mass_g
from .interfaces import save_interfaces
from .parts import get_part

PKG_DIR = Path(__file__).resolve().parent
AGENT_LIB_FILES = ["__init__.py", "spec.py", "geometry.py", "fea.py"]  # no parts/, no verifier
AGENT_TOOLS_DIR = PKG_DIR / "agent_tools"
SCAN_SUFFIXES = {".ply", ".stl", ".obj", ".pcd", ".xyz", ".off"}


LOAD_INFO_LEVELS = ("infer", "described", "coordinates")
# Agent resources (also stated in the instruction so the agent can plan its time).
CPUS, MEMORY_MB, AGENT_TIMEOUT_SEC = 8, 6144, 3600


def build_task(part_id: str, tasks_root: Path, variant: str = "synthetic", scan_dir: Path | None = None,
               seed: int = 0, with_fea_tool: bool = True, oracle_restore: bool = False,
               load_info: str = "infer", log=print) -> Path:
    """load_info controls what the agent is told about how the part was loaded:
    infer        nothing: minimal description, no supports/loads; the agent must output loads.json (default)
    described    installation and service load in words, no coordinates
    coordinates  exact load regions in the mounted frame (leaks hole positions; for reinforce-only ablations)
    """
    if load_info not in LOAD_INFO_LEVELS:
        raise ValueError(f"load_info must be one of {LOAD_INFO_LEVELS}")
    part = get_part(part_id)
    weak, strong = part.weak(), part.strong()
    spec = part.task_spec(mass_g(strong, 1.24e-3))
    mat = spec.material
    strong_mass = mass_g(strong, mat.density)

    suffix = (f"{variant}-s{seed}-{load_info}" + ("-nofea" if not with_fea_tool else "")
              + ("-oracle_restore" if oracle_restore else ""))
    task = Path(tasks_root) / f"{part_id}-{suffix}"
    if task.exists():
        shutil.rmtree(task)
    env, inputs, tools = task / "environment", task / "environment" / "inputs", task / "environment" / "tools"
    hidden, sol = task / "tests" / "hidden", task / "solution"
    for d in (inputs / "scan", tools, hidden, sol):
        d.mkdir(parents=True)

    # ---------------------------------------------------------------- reference FEA
    log(f"[{part_id}] reference FEA (weak + strong, {len(spec.load_cases)} load cases each)")
    weak_fea = {r.load_case: r.to_dict() for r in run_fea_cases(weak, spec.load_cases, mat, spec.fea_mesh_size, spec.fea_exclusion)}
    strong_fea = {r.load_case: r.to_dict() for r in run_fea_cases(strong, spec.load_cases, mat, spec.fea_mesh_size, spec.fea_exclusion)}
    vis = spec.visible_load_cases()[0].name
    hot, pdir = weak_fea[vis]["crack_origin"], weak_fea[vis]["crack_normal"]
    if part.crack_normal_hint is not None:
        hint = np.asarray(part.crack_normal_hint, float) / np.linalg.norm(part.crack_normal_hint)
        if abs(hint @ np.asarray(pdir)) > np.cos(np.radians(25)):
            pdir = hint.tolist()
    for name in weak_fea:
        log(f"   {name:<20} SF weak={weak_fea[name]['safety_factor']:.2f}  strong={strong_fea[name]['safety_factor']:.2f}")
    if weak_fea[vis]["safety_factor"] >= 1.0:
        log("   WARNING: weak part survives the visible load in FEA; increase the load or weaken the part.")
    if any(v["safety_factor"] < 1.0 for v in strong_fea.values()):
        log("   WARNING: strong part fails a load case in FEA.")

    # ---------------------------------------------------------------- scans
    if variant == "synthetic":
        log(f"[{part_id}] synthetic fracture at {[round(v, 1) for v in hot]} + virtual scan")
        fr = fracture(weak, hot, pdir, seed=seed)
        fr = scan_fragments(fr, ScanConfig(seed=seed))
        for i, (p, n) in enumerate(fr.scans):
            write_ply(inputs / "scan" / f"fragment_{i}.ply", p, n)
        plane_o, plane_n = hot, pdir
    elif variant == "physical":
        if scan_dir is None or not Path(scan_dir).exists():
            raise FileNotFoundError("physical variant needs --scan-dir with the scanner's mesh/point-cloud files")
        files = [f for f in sorted(Path(scan_dir).iterdir()) if f.suffix.lower() in SCAN_SUFFIXES]
        if not files:
            raise FileNotFoundError(f"no scan files ({sorted(SCAN_SUFFIXES)}) in {scan_dir}")
        for f in files:
            shutil.copy2(f, inputs / "scan" / f.name)
        # Physical break: the observed crack may differ from FEA. If break.json exists next to the
        # scans ({"origin": [...], "normal": [...]} in the mounted frame), it overrides the FEA hot spot.
        bj = Path(scan_dir) / "break.json"
        b = json.loads(bj.read_text()) if bj.exists() else {"origin": hot, "normal": pdir}
        plane_o, plane_n = b["origin"], b["normal"]
    else:
        raise ValueError(f"unknown variant {variant}")

    # ---------------------------------------------------------------- hidden ground truth
    export_step(weak, hidden / "weak.step")
    export_step(strong, hidden / "strong.step")
    spec.to_json(hidden / "spec.json")
    save_interfaces(part.interfaces(weak), hidden / "interfaces.json")
    (hidden / "reference.json").write_text(json.dumps({
        "weak_fea": weak_fea, "strong_fea": strong_fea,
        "weak_mass_g": mass_g(weak, mat.density), "strong_mass_g": strong_mass,
        "failure_location": plane_o,
        "fracture": {"origin": list(map(float, plane_o)), "normal": list(map(float, plane_n)), "zone_halfwidth": 3.0},
        "variant": variant, "seed": seed,
    }, indent=2))

    # ---------------------------------------------------------------- agent inputs
    pub = spec.public_view()
    context = spec.context_minimal if load_info == "infer" else spec.context
    (inputs / "context.md").write_text(context + "\n")
    (inputs / "constraints.md").write_text(spec.constraints_text + "\n")
    (inputs / "material.json").write_text(json.dumps(asdict(mat), indent=2))
    if load_info == "coordinates":
        (inputs / "load.json").write_text(json.dumps({"load_cases": pub["load_cases"], "description": spec.load_description}, indent=2))
        (inputs / "constraints.json").write_text(json.dumps(pub["constraints"], indent=2))
    if oracle_restore:
        export_step(weak, inputs / "intact_reference.step")

    lib = tools / "lib" / "mendcad"
    lib.mkdir(parents=True)
    files = AGENT_LIB_FILES if with_fea_tool else [f for f in AGENT_LIB_FILES if f != "fea.py"]
    for f in files:
        shutil.copy2(PKG_DIR / f, lib / f)
    shutil.copy2(AGENT_TOOLS_DIR / "render_views.py", tools / "render_views.py")
    if with_fea_tool:
        shutil.copy2(AGENT_TOOLS_DIR / "run_fea.py", tools / "run_fea.py")

    # ---------------------------------------------------------------- verifier, oracle, config
    shutil.copytree(PKG_DIR, task / "tests" / "lib" / "mendcad", ignore=shutil.ignore_patterns("__pycache__", "agent_tools"))
    _write(task / "tests" / "test.sh", TEST_SH, executable=True)
    export_step(weak, sol / "restored.step")
    export_step(strong, sol / "reinforced.step")
    (sol / "loads.json").write_text(json.dumps({"load_cases": pub["load_cases"]}, indent=2))
    _write(sol / "solve.sh", SOLVE_SH, executable=True)
    _write(env / "Dockerfile", DOCKERFILE)
    _write(task / "task.toml", TASK_TOML.format(name=f"mendcad/{task.name}", cpus=CPUS, memory_mb=MEMORY_MB, agent_timeout_sec=float(AGENT_TIMEOUT_SEC)))
    _write(task / "instruction.md", _instruction(spec, context, load_info, with_fea_tool=with_fea_tool,
                                                 oracle_restore=oracle_restore, n_scans=len(list((inputs / "scan").iterdir()))))
    log(f"[{part_id}] task written to {task}")
    return task


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)


LOADS_SCHEMA = """```json
{
  "load_cases": [{
    "name": "service",
    "fixed":  [{"kind": "cylinder", "center": [x, y, z], "axis": [ax, ay, az], "radius": r, "half_length": h}],
    "load":   [{"kind": "cylinder", "center": [x, y, z], "axis": [ax, ay, az], "radius": r, "half_length": h}],
    "force":  [fx, fy, fz],
    "rollers": [[{"kind": "box", "lo": [x0, y0, z0], "hi": [x1, y1, z1]}, 0]]
  }]
}
```
Coordinates are mm, in the frame of **your `restored.step`**. A region selects the part's boundary
faces: `cylinder` picks the surface of a hole/pin of that radius (+/-0.4 mm) within +/-`half_length` of
`center` along `axis`; `sphere` (`center`, `radius`) picks any surface within `radius` of a point;
`box` (`lo`, `hi`) picks surface inside an axis-aligned box. `fixed` faces are fully clamped; `load` faces
share `force` (newtons) uniformly; `rollers` (optional) are `[region, axis_index]` pairs that block motion
along one axis only (e.g. a face resting against a support); `extra_loads` (optional,
`[{"load": [regions], "force": [fx, fy, fz]}]`) are further loads applied at the same time. Graded
against the truth: the main `load` and `force`."""


def _instruction(spec, context, load_info, with_fea_tool, oracle_restore, n_scans) -> str:
    infer = load_info == "infer"
    restore_hint = ("- `intact_reference.step`: an intact model of the original part (you may use it as your "
                    "restored part).\n") if oracle_restore else ""
    if infer:
        load_section = (
            "## How was it loaded?\n"
            "Nobody recorded how this part was mounted or what it carried. **Work out from the part itself** "
            "(its features, where and how it broke, what it's evidently for) where it was held, where the "
            "load was applied, in which direction, and whether any face rested against something it pushed "
            "into (model that as a roller). The magnitude isn't recorded, but it was enough to break the part, so "
            "estimate it; it is graded only roughly (within a factor of 2). Your replacement will be checked "
            "against the part's real service loads, so a wrong guess will show up there too.\n")
        load_inputs = ""
    elif load_info == "described":
        load_section = f"## Service load\n{spec.load_description}\n"
        load_inputs = ""
    else:
        load_section = (f"## Service load\n{spec.load_description}\n\n`load.json` gives this load case as regions in "
                        f"the part's mounted frame ({_frame_note(spec.part_id)}), and `constraints.json` gives the "
                        "envelope and keep-out zones in that frame.\n")
        load_inputs = "- `load.json`, `constraints.json`: load case and limits in the mounted frame.\n"
    loads_out = (
        "3. `loads.json` (**required**): the load case you inferred, meaning the supports and load that broke the "
        "part, in this format:\n\n" + LOADS_SCHEMA + "\n"
        if infer else
        "3. Optional: `loads.json`: the service load as you modelled it (same format as `run_fea.py` takes; "
        "see the tool's docstring). It is scored if present.\n")
    fea_input = "your own `loads.json`" if load_info != "coordinates" else "`/app/inputs/load.json` (or your own file)"
    fea = (f"\n- `python /app/tools/run_fea.py <part.step> <loads.json>` runs linear-elastic FEA on a part with "
           f"{fea_input}, in the part's own frame. It reports hot-spot von Mises stress, safety factor "
           "(strength / stress), where the highest tensile stress is (`crack_origin`, `crack_normal`: where and "
           "along which plane a brittle part would crack) and how many faces each region matched (0 means the "
           "region missed the part).") if with_fea_tool else ""
    return f"""# Restore and reinforce a broken part

A part broke in service and was 3D-scanned after breaking. Your job:
(1) rebuild the original, intact part as a CAD solid; (2) design a stronger replacement that
still fits where the original went.

## The part
{context}

{load_section}
## Inputs (`/app/inputs/`)
- `scan/`: {n_scans} scan file(s) of the broken piece(s), in millimetres. Each fragment was scanned
  separately, so the files are in **arbitrary, unrelated poses**. Expect noise, small holes in
  coverage, and rough fracture surfaces.
- `context.md`: the description above. `constraints.md`: limits for the replacement (repeated below).
- `material.json`: material properties (`strength` is the allowable stress in MPa, `density` in g/mm^3).
{load_inputs}{restore_hint}
## Time and resources
- You have **{AGENT_TIMEOUT_SEC // 60} minutes** in total, then you are stopped and graded on whatever is in
  `/app/output/` at that moment. Missing files score 0.
- **Write a complete first version of every required output early** (within roughly the first third of
  your time), then overwrite files as you improve them. A good design that was never saved scores 0.
- The container has {CPUS} CPUs and {MEMORY_MB // 1024} GB of memory. One `run_fea.py` call on a part this size
  takes on the order of 10-30 s and up to ~2 GB of memory; load cases sharing the same supports are
  solved together almost for free. Don't run more FEA processes in parallel than memory allows.
- Keep individual commands short; run long sweeps in the background and check on them.

## Required outputs (`/app/output/`)
Output parts in any pose; the grader registers them to the ground truth. Use the **same pose**
for `restored.step`, `reinforced.step` and any coordinates you report.

1. `restored.step`: the original part as designed, intact: one closed solid, mm. Recover the
   design intent: true hole sizes and positions, flat faces, right angles. Don't just fill the
   crack in the scan.
2. `reinforced.step`: your strengthened replacement: one closed solid, mm. Limits:
{spec.constraints_text}
{loads_out}4. Optional: `diagnosis.json`: `{{"failure_location": [x, y, z], "cause": "..."}}`, in your restored.step frame.

## Scoring
- Restore: volumetric IoU with the true original, plus whether mating features are reproduced exactly.
- Reinforce: FEA under the part's real service load **plus additional load cases you are not shown**,
  compared with a reference reinforcement. The part scores 0 if it breaks any limit above.
{"- Load inference: supports, contact (rollers), load location, direction and rough magnitude compared with the truth, plus whether your load would really crack the original where it broke, along the same plane." if infer else ""}

## Tools available
- Python 3.12 with `cadquery`, `build123d`, `trimesh`, `numpy`, `scipy`, `gmsh`, `scikit-fem`, `matplotlib`.
- `python /app/tools/render_views.py <file.step|.ply|.stl> <out.png>` renders 4 views for inspection.{fea}
"""


def _frame_note(part_id: str) -> str:
    notes = {
        "l_bracket": "the wall is the plane X=0 with the part on +X, Z points up, Y runs across the width",
        "pillow_block": "the table is the plane Z=0 with the part on +Z; the shaft runs along Y through (x=0, z=32)",
        "crank_arm": "the shaft axis is Z through the origin, the hub's underside is Z=0, the arm runs along +X",
        "wall_hook": "the wall is the plane X=0 with the part on +X, Z points up, Y runs across the width",
    }
    if part_id in notes:
        return notes[part_id]
    from .parts import get_part
    return getattr(get_part(part_id), "frame_note", "see the part description")


TEST_SH = """#!/bin/bash
# Mend-Bench verifier entrypoint (Harbor). Writes /logs/verifier/{score.json,reward.json,reward.txt}.
set -uo pipefail
mkdir -p /logs/verifier /logs/verifier/agent_output
# Keep the agent's files with the job results (the container is deleted afterwards).
cp -r /app/output/. /logs/verifier/agent_output/ 2>/dev/null || true
export PYTHONPATH=/tests/lib
if ! python -m mendcad.cli verify --hidden /tests/hidden --output /app/output --logs /logs/verifier; then
  echo "verifier crashed" >&2
  [ -f /logs/verifier/reward.txt ] || echo 0 > /logs/verifier/reward.txt
fi
"""

SOLVE_SH = """#!/bin/bash
# Oracle: ground-truth weak part as the restoration, reference strong part as the reinforcement.
set -euo pipefail
mkdir -p /app/output
cp /solution/restored.step /app/output/restored.step
cp /solution/reinforced.step /app/output/reinforced.step
cp /solution/loads.json /app/output/loads.json
"""

DOCKERFILE = """# amd64: gmsh publishes no linux/aarch64 wheels; this also matches typical cloud runners.
FROM --platform=linux/amd64 python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \\
        libgl1 libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 libxi6 libsm6 libice6 libgomp1 \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir cadquery build123d trimesh numpy scipy gmsh scikit-fem rtree matplotlib \\
        shapely mapbox_earcut cholespy pypardiso networkx embreex
WORKDIR /app
COPY inputs/ /app/inputs/
COPY tools/ /app/tools/
ENV PYTHONPATH=/app/tools/lib MPLBACKEND=Agg
RUN mkdir -p /app/output
"""

TASK_TOML = """schema_version = "1.4"

[task]
name = "{name}"

[metadata]
category = "cad"
difficulty_explanation = "Scan-to-CAD restoration of a broken part plus FEA-checked reinforcement"

[verifier]
timeout_sec = 1200.0

[agent]
timeout_sec = {agent_timeout_sec}

[environment]
cpus = {cpus}
memory_mb = {memory_mb}
build_timeout_sec = 1200
"""
