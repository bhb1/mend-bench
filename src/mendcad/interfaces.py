"""Mating-interface extraction (from ground truth) and checking (on agent output).

An interface is a surface that must stay where it is for the part to fit:
bolt holes, mounting faces, bores. We sample points on the ground-truth face
with *outward* normals n. A candidate solid preserves the interface at a point p
if p - delta*n is inside material and p + delta*n is outside. This is
representation-independent (works for B-rep or faceted STEP) and enforces both
position and size to within +/- delta.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder

from .geometry import tessellate


@dataclass
class Interface:
    name: str
    points: np.ndarray  # (N, 3)
    normals: np.ndarray  # (N, 3), outward from material


# --------------------------------------------------------------------------- face selectors
def cylinder_params(face: cq.Face):
    s = BRepAdaptor_Surface(face.wrapped)
    if s.GetType() != GeomAbs_Cylinder:
        return None
    c = s.Cylinder()
    loc, d = c.Axis().Location(), c.Axis().Direction()
    return np.array([loc.X(), loc.Y(), loc.Z()]), np.array([d.X(), d.Y(), d.Z()]), c.Radius()


def find_hole_faces(solid: cq.Shape, center, axis, radius, tol: float = 0.05) -> list[cq.Face]:
    """Cylindrical faces with the given radius whose axis passes through `center` along `axis`."""
    center, axis = np.asarray(center, float), np.asarray(axis, float) / np.linalg.norm(axis)
    out = []
    for f in solid.Faces():
        p = cylinder_params(f)
        if p is None:
            continue
        loc, d, r = p
        if abs(r - radius) > tol or abs(abs(np.dot(d, axis)) - 1) > 1e-3:
            continue
        off = loc - center
        if np.linalg.norm(off - np.dot(off, axis) * axis) < tol:
            out.append(f)
    return out


def find_planar_faces(solid: cq.Shape, normal, point, tol: float = 0.05) -> list[cq.Face]:
    """Planar faces lying in the plane through `point` with the given normal."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    out = []
    for f in solid.Faces():
        if f.geomType() != "PLANE":
            continue
        c = f.Center()
        fn = f.normalAt(c)
        if abs(abs(np.dot([fn.x, fn.y, fn.z], n)) - 1) > 1e-3:
            continue
        if abs(np.dot(np.array([c.x, c.y, c.z]) - point, n)) < tol:
            out.append(f)
    return out


# --------------------------------------------------------------------------- sampling
def sample_interface(name: str, faces: list[cq.Face], solid: cq.Shape, n: int = 300, seed: int = 0) -> Interface:
    """Sample points on faces and orient normals outward using the solid."""
    if not faces:
        raise ValueError(f"interface '{name}': no faces selected")
    meshes = [tessellate(f, tol=0.02) for f in faces]
    m = trimesh.util.concatenate(meshes)
    pts, fid = trimesh.sample.sample_surface_even(m, n, seed=seed)
    nrm = m.face_normals[fid]
    solid_mesh = tessellate(solid, tol=0.02)
    probe = 0.05
    inside_minus = solid_mesh.contains(pts - probe * nrm)
    nrm = np.where(inside_minus[:, None], nrm, -nrm)  # flip so that p - n*probe is inside
    return Interface(name, np.asarray(pts), np.asarray(nrm))


def save_interfaces(ifaces: list[Interface], path: Path) -> None:
    Path(path).write_text(json.dumps(
        {i.name: {"points": i.points.round(5).tolist(), "normals": i.normals.round(6).tolist()} for i in ifaces}
    ))


def load_interfaces(path: Path) -> list[Interface]:
    d = json.loads(Path(path).read_text())
    return [Interface(k, np.array(v["points"]), np.array(v["normals"])) for k, v in d.items()]


# --------------------------------------------------------------------------- checking
def check_interfaces(mesh: trimesh.Trimesh, ifaces: list[Interface], delta: float = 0.3,
                     pass_frac: float = 0.9) -> dict:
    """Per-interface pass rate on an (aligned) candidate mesh."""
    out = {}
    for i in ifaces:
        inside = mesh.contains(i.points - delta * i.normals)
        outside = ~mesh.contains(i.points + delta * i.normals)
        rate = float((inside & outside).mean())
        out[i.name] = {"pass_rate": rate, "ok": rate >= pass_frac}
    out_all = all(v["ok"] for v in out.values())
    mean_rate = float(np.mean([v["pass_rate"] for v in out.values()])) if out else 1.0
    return {"per_interface": out, "all_ok": out_all, "mean_pass_rate": mean_rate}
