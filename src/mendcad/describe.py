"""List a STEP part's mating-feature candidates with short IDs, so part.json can refer to them.

    H<n>  cylindrical face (hole, pin or boss): centre on axis, axis, radius, axial extent, inside/outside
    P<n>  planar face: centre point, outward normal, area

Holes (concave cylinders, material outside the radius) are what supports and loads usually sit on.
IDs are stable for a given STEP file (sorted by position), not across different files.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cadquery as cq
import numpy as np

from .geometry import check_validity, load_step, mass_g, single_solid
from .interfaces import cylinder_params


@dataclass
class Feature:
    id: str
    kind: str  # "hole" | "boss" | "plane"
    center: list[float]
    axis: list[float] | None = None  # cylinders
    radius: float | None = None
    length: float | None = None
    normal: list[float] | None = None  # planes (outward)
    area: float | None = None


def _round(v, n=3):
    return [round(float(x), n) for x in v]


def describe(shape) -> dict:
    solid = single_solid(shape)
    cyls, planes = [], []
    for f in solid.Faces():
        p = cylinder_params(f)
        if p is not None:
            loc, d, r = p
            d = d / np.linalg.norm(d)
            if np.argmax(np.abs(d)) is not None and d[np.argmax(np.abs(d))] < 0:
                d = -d
            verts = np.array([[v.X, v.Y, v.Z] for v in f.Vertices()]) if f.Vertices() else np.array([loc])
            bb = f.BoundingBox()
            corners = np.array([[bb.xmin, bb.ymin, bb.zmin], [bb.xmax, bb.ymax, bb.zmax]])
            ts = np.r_[(verts - loc) @ d, (corners - loc) @ d]
            t0, t1 = ts.min(), ts.max()
            c = loc + d * (t0 + t1) / 2
            # hole (concave) if a point just inside the radius is empty; boss/round if it is material
            v0 = verts[0] if len(verts) else loc + d * t0
            q = v0 + d * ((t0 + t1) / 2 - (v0 - loc) @ d)
            foot = loc + d * ((q - loc) @ d)
            u = (q - foot) / (np.linalg.norm(q - foot) + 1e-12)
            probe = foot + u * max(r - 0.3, r * 0.5)
            kind = "boss" if solid.isInside(cq.Vector(*probe), 1e-3) else "hole"
            cyls.append(Feature("", kind, _round(c), _round(d, 4), round(float(r), 3), round(float(t1 - t0), 2)))
        elif f.geomType() == "PLANE":
            c = f.Center()
            n = f.normalAt(c)
            planes.append(Feature("", "plane", _round([c.x, c.y, c.z]), normal=_round([n.x, n.y, n.z], 4),
                                  area=round(float(f.Area()), 1)))
    # merge cylinder faces that are halves of the same hole (same axis line and radius)
    merged: list[Feature] = []
    for c in cyls:
        for m in merged:
            if m.kind == c.kind and abs(m.radius - c.radius) < 1e-3 and abs(abs(np.dot(m.axis, c.axis)) - 1) < 1e-4:
                off = np.subtract(c.center, m.center)
                if np.linalg.norm(off - np.dot(off, m.axis) * np.asarray(m.axis)) < 1e-3:
                    break
        else:
            merged.append(c)
    merged.sort(key=lambda f: (f.kind != "hole", -f.radius, f.center))
    planes.sort(key=lambda f: -f.area)
    for i, f in enumerate(merged):
        f.id = f"H{i + 1}"
    for i, f in enumerate(planes):
        f.id = f"P{i + 1}"
    bb = solid.BoundingBox()
    v = check_validity(solid)
    return {
        "valid": v.ok, "validity_reason": v.reason,
        "bbox": [_round([bb.xmin, bb.ymin, bb.zmin], 2), _round([bb.xmax, bb.ymax, bb.zmax], 2)],
        "volume_mm3": round(float(solid.Volume()), 1), "mass_g_pla": round(mass_g(solid, 1.24e-3), 2),
        "cylinders": [asdict(f) for f in merged], "planes": [asdict(f) for f in planes],
    }


def print_description(path: Path) -> dict:
    d = describe(load_step(Path(path)))
    print(f"{path}: valid={d['valid']} ({d['validity_reason']}), bbox {d['bbox'][0]} .. {d['bbox'][1]}, "
          f"{d['volume_mm3']} mm^3, {d['mass_g_pla']} g PLA")
    for c in d["cylinders"]:
        print(f"  {c['id']:4s} {c['kind']:4s} r={c['radius']:<7} len={c['length']:<6} center={c['center']} axis={c['axis']}")
    for p in d["planes"][:20]:
        print(f"  {p['id']:4s} plane area={p['area']:<8} center={p['center']} normal={p['normal']}")
    if len(d["planes"]) > 20:
        print(f"  ... {len(d['planes']) - 20} more planes (see --json)")
    return d


if __name__ == "__main__":
    import sys
    for a in sys.argv[1:]:
        print_description(Path(a))
        print()
