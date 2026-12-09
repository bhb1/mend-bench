"""Serializable task specification: regions, load cases, materials, constraints.

All coordinates are in millimetres in the part's *mounted frame* (the frame the
ground-truth CAD is modelled in). Forces are in newtons, stresses in MPa.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- regions
@dataclass
class Region:
    """Selects boundary facets of an FE mesh by facet-midpoint location.

    kind="cylinder": midpoints whose radial distance from the axis is within
        [radius - tol, radius + tol] and whose axial offset from `center` is
        within +/- half_length. Used for bolt holes / pins.
    kind="box": midpoints inside the axis-aligned box [lo, hi].
    kind="sphere": midpoints within `radius` of `center` (any surface patch).
    kind="obox": oriented box: `center`, `frame` (3 unit axes as rows), `half` (half-extents along them).
                 Produced when an axis-aligned box is moved into another frame.
    """

    kind: str
    center: list[float] | None = None
    axis: list[float] | None = None
    radius: float | None = None
    half_length: float | None = None
    tol: float = 0.4
    lo: list[float] | None = None
    hi: list[float] | None = None
    frame: list[list[float]] | None = None
    half: list[float] | None = None

    def contains(self, x: np.ndarray) -> np.ndarray:
        """x: (3, N) points -> (N,) bool."""
        if self.kind == "cylinder":
            c = np.asarray(self.center, float)[:, None]
            a = np.asarray(self.axis, float)
            a = (a / np.linalg.norm(a))[:, None]
            d = x - c
            axial = (d * a).sum(0)
            radial = np.linalg.norm(d - axial * a, axis=0)
            return (np.abs(radial - self.radius) <= self.tol) & (np.abs(axial) <= self.half_length)
        if self.kind == "box":
            lo = np.asarray(self.lo, float)[:, None]
            hi = np.asarray(self.hi, float)[:, None]
            return np.all((x >= lo) & (x <= hi), axis=0)
        if self.kind == "sphere":
            c = np.asarray(self.center, float)[:, None]
            return np.linalg.norm(x - c, axis=0) <= self.radius
        if self.kind == "obox":
            c = np.asarray(self.center, float)[:, None]
            local = np.asarray(self.frame, float) @ (x - c)
            return np.all(np.abs(local) <= np.asarray(self.half, float)[:, None], axis=0)
        raise ValueError(f"unknown region kind {self.kind}")

    def center_point(self) -> np.ndarray:
        if self.kind == "box":
            return (np.asarray(self.lo, float) + np.asarray(self.hi, float)) / 2
        return np.asarray(self.center, float)

    def transformed(self, T: np.ndarray) -> "Region":
        """Region mapped by a 4x4 rigid transform. Boxes can't rotate, so they become bounding spheres."""
        R, t = T[:3, :3], T[:3, 3]
        c = (R @ self.center_point() + t).tolist()
        if self.kind == "cylinder":
            return Region("cylinder", c, (R @ np.asarray(self.axis, float)).tolist(), self.radius, self.half_length, self.tol)
        if self.kind == "sphere":
            return Region("sphere", c, radius=self.radius)
        if self.kind == "obox":
            return Region("obox", c, frame=(np.asarray(self.frame, float) @ R.T).tolist(), half=list(self.half))
        half = ((np.asarray(self.hi, float) - np.asarray(self.lo, float)) / 2).tolist()
        return Region("obox", c, frame=R.T.tolist(), half=half)  # rows = box axes expressed in the new frame

    @staticmethod
    def cylinder(center, axis, radius, half_length, tol=0.4) -> "Region":
        return Region("cylinder", list(center), list(axis), float(radius), float(half_length), tol)

    @staticmethod
    def box(lo, hi) -> "Region":
        return Region("box", lo=list(lo), hi=list(hi))

    @staticmethod
    def from_dict(d: dict) -> "Region":
        allowed = {"kind", "center", "axis", "radius", "half_length", "tol", "lo", "hi", "frame", "half"}
        r = Region(**{k: v for k, v in d.items() if k in allowed})
        if r.kind not in {"cylinder", "box", "sphere", "obox"}:
            raise ValueError(f"unknown region kind {r.kind!r}")
        return r


def _extra_load(e) -> tuple[list["Region"], list[float]]:
    """{"load": [regions], "force": [...]} (agent format) or [[regions], force] (serialized LoadCase)."""
    regs, frc = (e["load"], e["force"]) if isinstance(e, dict) else e
    return [Region.from_dict(r) for r in regs], [float(v) for v in frc]


def load_cases_from_dict(d: dict) -> list["LoadCase"]:
    """Parse {"load_cases": [...]} as written by the task builder or by an agent."""
    out = []
    for i, lc in enumerate(d["load_cases"]):
        out.append(LoadCase(
            lc.get("name", f"case_{i}"),
            [Region.from_dict(r) for r in lc.get("fixed", [])],
            [Region.from_dict(r) for r in lc.get("load", [])],
            [float(v) for v in lc["force"]],
            False,
            [(Region.from_dict(r), int(c)) for r, c in lc.get("rollers", [])],
            [_extra_load(e) for e in lc.get("extra_loads", [])],
        ))
    return out


@dataclass
class LoadCase:
    name: str
    fixed: list[Region]
    load: list[Region]
    force: list[float]  # total force vector [N], spread uniformly over load facets
    hidden: bool = False
    # Roller supports: (region, component) pairs; component 0/1/2 = x/y/z displacement held at 0.
    # Used for contact against a wall/table where the part pushes into the support.
    rollers: list[tuple[Region, int]] = field(default_factory=list)
    # Further loads applied at the same time: (regions, force) pairs, each force spread over its regions.
    # E.g. a shaft used as a lever bears on both ends of a bore, in opposite directions.
    extra_loads: list[tuple[list[Region], list[float]]] = field(default_factory=list)


@dataclass
class Material:
    name: str = "PLA (FDM)"
    E: float = 3500.0  # MPa
    nu: float = 0.36
    strength: float = 40.0  # MPa, allowable used for safety factor
    density: float = 1.24e-3  # g / mm^3


@dataclass
class Constraints:
    envelope_lo: list[float]
    envelope_hi: list[float]
    keepouts: list[Region] = field(default_factory=list)  # box or cylinder (solid) regions
    mass_cap_g: float | None = None
    envelope_tol: float = 0.25


@dataclass
class TaskSpec:
    """Agent-facing text comes in levels so tasks can withhold load information:
    context_minimal  what the part is, with no hint of supports or load points (load_info="infer")
    context          how it is installed and used (load_info="described"/"coordinates")
    load_description the service load in words (load_info="described"/"coordinates")
    constraints_text replacement limits stated relative to the part's own features (no coordinates)
    """

    part_id: str
    context: str
    load_description: str
    material: Material
    constraints: Constraints
    load_cases: list[LoadCase]
    fea_mesh_size: float  # mm, fixed for all FEA runs in this task
    fea_exclusion: float  # mm, ignore stress this close to BC/load facets
    context_minimal: str = ""
    constraints_text: str = ""

    # ------------------------------------------------------------------ io
    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def from_json(path: Path) -> "TaskSpec":
        d = json.loads(Path(path).read_text())
        reg = lambda r: Region(**r)  # noqa: E731
        lcs = [
            LoadCase(l["name"], [reg(r) for r in l["fixed"]], [reg(r) for r in l["load"]], l["force"], l["hidden"],
                     [(reg(r), int(c)) for r, c in l.get("rollers", [])],
                     [([reg(r) for r in regs], list(frc)) for regs, frc in l.get("extra_loads", [])])
            for l in d["load_cases"]
        ]
        c = d["constraints"]
        cons = Constraints(c["envelope_lo"], c["envelope_hi"], [reg(r) for r in c["keepouts"]], c["mass_cap_g"], c["envelope_tol"])
        return TaskSpec(
            d["part_id"], d["context"], d["load_description"], Material(**d["material"]), cons, lcs,
            d["fea_mesh_size"], d["fea_exclusion"], d.get("context_minimal", ""), d.get("constraints_text", ""),
        )

    def visible_load_cases(self) -> list[LoadCase]:
        return [l for l in self.load_cases if not l.hidden]

    def public_view(self) -> dict:
        """What the agent is allowed to see (no hidden load cases)."""
        d = asdict(self)
        d["load_cases"] = [asdict(l) for l in self.visible_load_cases()]
        return d


def rotate_force(force, axis, degrees) -> list[float]:
    """Rotate a force vector about `axis` (Rodrigues). Used to build hidden load cases."""
    f = np.asarray(force, float)
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    t = np.radians(degrees)
    r = f * np.cos(t) + np.cross(k, f) * np.sin(t) + k * np.dot(k, f) * (1 - np.cos(t))
    return [float(v) for v in r]
