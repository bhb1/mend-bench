"""Base class for a benchmark part: a parametric model with weak and strong variants."""

from __future__ import annotations

from abc import ABC, abstractmethod

import cadquery as cq

from ..interfaces import Interface, sample_interface
from ..spec import TaskSpec


class PartDefinition(ABC):
    part_id: str
    weak_params: dict
    strong_params: dict
    # Parameters the naive baseline is allowed to scale (wall/plate thicknesses).
    thickness_params: tuple[str, ...] = ()
    # Optional: direction a synthetic crack should run across (plane normal). If the FEA tensile direction
    # is within 25 degrees of it, the synthetic fracture uses this instead, so a crack at a sharp root
    # runs across the member rather than tilting into a neighbouring plate.
    crack_normal_hint: tuple[float, float, float] | None = None

    @abstractmethod
    def build(self, **params) -> cq.Workplane:
        """Return the part as a single-solid Workplane in the mounted frame (mm)."""

    @abstractmethod
    def interface_faces(self, solid: cq.Shape) -> dict[str, list[cq.Face]]:
        """Name -> faces on `solid` that must be preserved (holes, mounting faces)."""

    @abstractmethod
    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        """Loads, material, constraints, and agent-facing descriptions."""

    # ------------------------------------------------------------------ helpers
    def weak(self) -> cq.Shape:
        return self.build(**self.weak_params).val()

    def strong(self) -> cq.Shape:
        return self.build(**self.strong_params).val()

    def interfaces(self, solid: cq.Shape | None = None, n: int = 300) -> list[Interface]:
        solid = solid if solid is not None else self.weak()
        return [sample_interface(k, faces, solid, n=n) for k, faces in self.interface_faces(solid).items()]

    def naive_params(self, scale: float) -> dict:
        """Weak parameters with every thickness multiplied by `scale` (naive-thickening baseline)."""
        p = dict(self.weak_params)
        for k in self.thickness_params:
            p[k] = p[k] * scale
        return p
