"""Small CadQuery helpers shared by part generators."""

from __future__ import annotations

import cadquery as cq


def cyl(r: float, p0, p1) -> cq.Workplane:
    """Solid cylinder of radius r from point p0 to point p1."""
    d = cq.Vector(*p1) - cq.Vector(*p0)
    return cq.Workplane().add(cq.Solid.makeCylinder(r, d.Length, cq.Vector(*p0), d.normalized()))


def box(lo, hi) -> cq.Workplane:
    lo, hi = cq.Vector(*lo), cq.Vector(*hi)
    return cq.Workplane().add(cq.Solid.makeBox(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, pnt=lo))


def xz_prism(pts, y0: float, y1: float) -> cq.Workplane:
    """Polygon given in (x, z), extruded from y0 to y1."""
    return cq.Workplane("XZ", origin=(0, y1, 0)).polyline(pts).close().extrude(y1 - y0)


def xy_prism(pts, z0: float, z1: float) -> cq.Workplane:
    """Polygon given in (x, y), extruded from z0 to z1."""
    return cq.Workplane("XY", origin=(0, 0, z0)).polyline(pts).close().extrude(z1 - z0)


def one_solid(wp: cq.Workplane) -> cq.Workplane:
    solids = wp.val().Solids() if hasattr(wp.val(), "Solids") else [wp.val()]
    if len(solids) != 1:
        raise ValueError(f"expected one solid, got {len(solids)}")
    return cq.Workplane().add(solids[0])
