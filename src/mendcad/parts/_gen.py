"""Shared base for the generated parts: each part supplies geometry, interfaces, loads and limits as data.

A subclass sets the class attributes below and implements `build(**params)`, `loads()` and `limits()`.
Hidden load cases tilt every force of the visible case together by `hidden_tilt_deg` both ways about
two axes perpendicular to the main force (as for the STEP-defined parts).
"""

from __future__ import annotations

import numpy as np

from ..interfaces import find_hole_faces, find_planar_faces
from ..spec import Constraints, LoadCase, Material, Region, TaskSpec, rotate_force
from .base import PartDefinition


def perp_axes(f) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f, float) / np.linalg.norm(f)
    a = np.cross(f, [1.0, 0, 0] if abs(f[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(f, a)


def hole(name, center, axis, radius) -> dict:
    return {"name": name, "kind": "hole", "center": center, "axis": axis, "radius": radius}


def plane(name, point, normal) -> dict:
    return {"name": name, "kind": "plane", "point": point, "normal": normal}


class GenPart(PartDefinition):
    frame_note: str = "see the part description"
    interface_specs: list[dict] = []
    context_minimal: str = ("A 3D-printed (PLA) part. It broke in service. Nothing is recorded about how it was "
                            "mounted or what loaded it.")
    context: str = ""
    load_description: str = ""
    constraints_text: str = ""        # without the mass line, which is added from the cap
    mass_cap_factor: float = 1.05     # x strong mass: tight, so the replacement has to be efficient
    hidden_tilt_deg: float = 15.0
    case_name: str = "service"
    fea_mesh_size: float = 1.4
    fea_exclusion: float = 2.0

    def loads(self):
        """-> (fixed regions, load regions, force, rollers [(region, axis)], extra_loads [([regions], force)])"""
        raise NotImplementedError

    def limits(self):
        """-> (envelope_lo, envelope_hi, keepout regions)"""
        raise NotImplementedError

    def interface_faces(self, solid):
        out = {}
        for it in self.interface_specs:
            if it["kind"] == "hole":
                out[it["name"]] = find_hole_faces(solid, it["center"], it["axis"], it["radius"])
            else:
                out[it["name"]] = find_planar_faces(solid, it["normal"], it["point"])
        return out

    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        fixed, load, f, rollers, extra = self.loads()
        f = [float(v) for v in f]
        cases = [LoadCase(self.case_name, fixed, load, f, rollers=rollers, extra_loads=extra)]
        t = self.hidden_tilt_deg
        if t > 0:
            a, b = perp_axes(f)
            for nm, ax, deg in (("hidden_tilt_a+", a, t), ("hidden_tilt_a-", a, -t),
                                ("hidden_tilt_b+", b, t), ("hidden_tilt_b-", b, -t)):
                cases.append(LoadCase(nm, fixed, load, rotate_force(f, ax, deg), hidden=True, rollers=rollers,
                                      extra_loads=[(r, rotate_force(e, ax, deg)) for r, e in extra]))
        lo, hi, keepouts = self.limits()
        cap = round(self.mass_cap_factor * strong_mass_g, 2)
        return TaskSpec(
            part_id=self.part_id,
            context=self.context or self.context_minimal,
            load_description=self.load_description,
            material=Material(),
            constraints=Constraints(list(lo), list(hi), keepouts, cap),
            load_cases=cases,
            fea_mesh_size=self.fea_mesh_size,
            fea_exclusion=self.fea_exclusion,
            context_minimal=self.context_minimal,
            constraints_text=self.constraints_text.rstrip("\n") + f"\n- Mass at most {cap} g.",
        )


def cyl_region(center, axis, r, half_length, tol=0.4) -> Region:
    return Region.cylinder(tuple(center), tuple(axis), r, half_length=half_length, tol=tol)


def box_region(lo, hi) -> Region:
    return Region.box(tuple(lo), tuple(hi))
