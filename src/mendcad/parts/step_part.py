"""Benchmark parts defined by STEP files plus a JSON spec (for parts designed in CAD and printed).

A spec file `<repo>/Parts/<name>.json` names the weak and strong STEP files (same folder, same frame) and
gives, in that frame (mm, N):

  part_id, weak_step, strong_step
  context_minimal, context, load_description, constraints_text   agent-facing text
  load_case: {fixed: [region], load: [region], force: [fx,fy,fz], rollers: [[region, axis], ...],
              extra_loads: [{load: [region], force: [...]}]}
             or, instead of load/force, a lever: a rigid shaft in a bore, pushed sideways at its free end:
              lever: {axis_origin, axis, height_mm, force_N, direction, far_zone: region, near_zone: region}
              height_mm is where along the axis (from axis_origin) the hand force is applied; the shaft bears
              on the bore at the far zone (pushing along `direction`) and the near zone (pushing back).
  hidden_tilt_deg      hidden load cases tilt the force by this angle both ways about two axes perpendicular to it
  interfaces: [{name, kind: "hole", center, axis, radius} | {name, kind: "plane", point, normal}]
  envelope: {lo, hi}, keepouts: [region], mass_cap_factor (x strong mass)
  fea: {mesh_size, exclusion}
  crack_normal_hint    optional, see PartDefinition

Regions use the same format as loads.json (see spec.Region): cylinder / box / sphere.
"""

from __future__ import annotations

import json
from pathlib import Path

import cadquery as cq
import numpy as np

from ..geometry import load_step, single_solid
from ..interfaces import find_hole_faces, find_planar_faces
from ..spec import Constraints, LoadCase, Material, Region, TaskSpec, rotate_force
from .base import PartDefinition

STEP_PARTS_DIR = Path(__file__).resolve().parents[3] / "Parts"


def _perp_axes(f) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f, float) / np.linalg.norm(f)
    a = np.cross(f, [1.0, 0, 0] if abs(f[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(f, a)


class StepPart(PartDefinition):
    thickness_params = ()  # no parametric thickening: the naive baseline is not available

    def __init__(self, spec_path: Path):
        self.spec_path = Path(spec_path)
        self.cfg = json.loads(self.spec_path.read_text())
        self.part_id = self.cfg["part_id"]
        self.weak_params = {"which": "weak"}
        self.strong_params = {"which": "strong"}
        hint = self.cfg.get("crack_normal_hint")
        self.crack_normal_hint = tuple(hint) if hint else None
        self._cache: dict[str, cq.Solid] = {}

    def build(self, which: str) -> cq.Workplane:
        if which not in self._cache:
            self._cache[which] = single_solid(load_step(self.spec_path.parent / self.cfg[f"{which}_step"]))
        return cq.Workplane().add(self._cache[which])

    def interface_faces(self, solid):
        out = {}
        for it in self.cfg["interfaces"]:
            if it["kind"] == "hole":
                out[it["name"]] = find_hole_faces(solid, it["center"], it["axis"], it["radius"])
            elif it["kind"] == "plane":
                out[it["name"]] = find_planar_faces(solid, it["normal"], it["point"])
            else:
                raise ValueError(f"{self.part_id}: unknown interface kind {it['kind']!r}")
        return out

    def _lever_loads(self, lv: dict):
        o, a = np.asarray(lv["axis_origin"], float), np.asarray(lv["axis"], float)
        a /= np.linalg.norm(a)
        d = np.asarray(lv["direction"], float)
        d /= np.linalg.norm(d)
        far, near = Region.from_dict(lv["far_zone"]), Region.from_dict(lv["near_zone"])
        pos = lambda r: float((r.center_point() - o) @ a)  # noqa: E731
        f_far, f_near = lever_bore_forces(float(lv["height_mm"]), pos(far), pos(near), float(lv["force_N"]))
        return [far], (d * f_far).tolist(), [([near], (-d * f_near).tolist())]

    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        c = self.cfg
        lc = c["load_case"]
        fixed = [Region.from_dict(r) for r in lc["fixed"]]
        rollers = [(Region.from_dict(r), int(ax)) for r, ax in lc.get("rollers", [])]
        if "lever" in lc:
            load, f, extra = self._lever_loads(lc["lever"])
        else:
            load = [Region.from_dict(r) for r in lc["load"]]
            f = [float(v) for v in lc["force"]]
            extra = [([Region.from_dict(r) for r in e["load"]], [float(v) for v in e["force"]]) for e in lc.get("extra_loads", [])]
        cases = [LoadCase(lc.get("name", "service"), fixed, load, f, rollers=rollers, extra_loads=extra)]
        tilt = float(c.get("hidden_tilt_deg", 15))
        if tilt > 0:
            a, b = _perp_axes(f)
            for nm, ax, deg in (("hidden_tilt_a+", a, tilt), ("hidden_tilt_a-", a, -tilt),
                                ("hidden_tilt_b+", b, tilt), ("hidden_tilt_b-", b, -tilt)):
                cases.append(LoadCase(nm, fixed, load, rotate_force(f, ax, deg), hidden=True, rollers=rollers,
                                      extra_loads=[(r, rotate_force(e, ax, deg)) for r, e in extra]))
        cap = round(float(c.get("mass_cap_factor", 1.1)) * strong_mass_g, 2)
        cons = Constraints(c["envelope"]["lo"], c["envelope"]["hi"], [Region.from_dict(r) for r in c.get("keepouts", [])], cap)
        fea = c.get("fea", {})
        return TaskSpec(
            part_id=self.part_id,
            context=c.get("context", c["context_minimal"]),
            load_description=c.get("load_description", ""),
            material=Material(),
            constraints=cons,
            load_cases=cases,
            fea_mesh_size=float(fea.get("mesh_size", 1.6)),
            fea_exclusion=float(fea.get("exclusion", 2.5)),
            context_minimal=c["context_minimal"],
            constraints_text=c["constraints_text"].rstrip("\n") + f"\n- Mass at most {cap} g.",
        )


def lever_bore_forces(height: float, far: float, near: float, hand_force: float) -> tuple[float, float]:
    """Rigid shaft pushed sideways with `hand_force` at `height` along its axis, bearing on a bore at
    positions `far` and `near`. Returns (F_far, F_near): the bore is pushed with F_far along the hand
    force at the far zone and F_near against it at the near zone (moments about the near zone)."""
    f_far = hand_force * (height - near) / (far - near)
    return f_far, f_far - hand_force


def discover() -> dict[str, Path]:
    """part_id -> spec path for every Parts/*.json."""
    out = {}
    if STEP_PARTS_DIR.is_dir():
        for p in sorted(STEP_PARTS_DIR.glob("*.json")):
            try:
                out[json.loads(p.read_text())["part_id"]] = p
            except Exception:  # noqa: BLE001 - a half-written spec shouldn't break the registry
                continue
    return out
