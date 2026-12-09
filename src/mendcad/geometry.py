"""STEP I/O, validity checks, tessellation and geometric comparison metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------- loading / validity
@dataclass
class Validity:
    ok: bool
    reason: str
    n_solids: int = 0
    volume: float = 0.0


def load_step(path: Path) -> cq.Shape:
    """Load a STEP file into a single cq.Shape (a Compound if it holds several solids)."""
    wp = cq.importers.importStep(str(path))
    shapes = wp.vals()
    if len(shapes) == 1:
        return shapes[0]
    return cq.Compound.makeCompound(shapes)


def check_validity(shape: cq.Shape) -> Validity:
    """Gate: exactly one valid, closed solid with positive volume."""
    solids = shape.Solids()
    if len(solids) != 1:
        return Validity(False, f"expected 1 solid, found {len(solids)}", len(solids))
    s = solids[0]
    if not s.isValid():
        return Validity(False, "solid is not valid (BRepCheck failed)", 1)
    vol = s.Volume()
    if vol <= 1e-6:
        return Validity(False, "solid has zero/negative volume", 1, vol)
    mesh = tessellate(s)
    if not mesh.is_watertight:
        return Validity(False, "tessellated solid is not watertight", 1, vol)
    return Validity(True, "ok", 1, vol)


def single_solid(shape: cq.Shape) -> cq.Solid:
    return shape.Solids()[0]


def export_step(shape: cq.Shape | cq.Workplane, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(shape, str(path), exportType="STEP")


# --------------------------------------------------------------------------- tessellation
def tessellate(shape: cq.Shape, tol: float = 0.05, angular_tol: float = 0.2) -> trimesh.Trimesh:
    """Triangulate a shape. OCC's mesher sometimes leaves neighbouring faces' edge discretizations
    unmatched (gaps along shared edges) for some settings, so a closed solid that doesn't come out
    watertight is retried with coarser angular/linear tolerances before giving up."""
    m = None
    for t, a in ((tol, angular_tol), (tol, 0.5), (2 * tol, 0.5), (tol, 0.35), (4 * tol, 0.6)):
        verts, tris = shape.tessellate(t, a)
        v = np.array([[p.x, p.y, p.z] for p in verts], float)
        f = np.array(tris, int)
        m = trimesh.Trimesh(v, f, process=True)
        m.merge_vertices()
        if m.is_watertight or not shape.Solids():
            break
    trimesh.repair.fix_normals(m)
    return m


def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    pts, fid = trimesh.sample.sample_surface_even(mesh, n, seed=seed)
    return np.asarray(pts), mesh.face_normals[fid]


# --------------------------------------------------------------------------- transforms
def transform_shape(shape: cq.Shape, T: np.ndarray) -> cq.Shape:
    """Apply a 4x4 rigid transform (rotation is re-orthonormalized first; OCC rejects tiny skew)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf

    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    t = T[:3, 3]
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for v in (R[0, 0], R[0, 1], R[0, 2], t[0],
                                         R[1, 0], R[1, 1], R[1, 2], t[1],
                                         R[2, 0], R[2, 1], R[2, 2], t[2])))
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, trsf, True).Shape())


# --------------------------------------------------------------------------- metrics
def boolean_iou(a: cq.Shape, b: cq.Shape) -> float:
    """Exact volumetric IoU via OCC booleans, falling back to point sampling."""
    try:
        inter = a.intersect(b).Volume()
        union = a.fuse(b).Volume()
        va, vb = a.Volume(), b.Volume()
        # OCC sometimes "succeeds" with a wrong (e.g. empty) result on nearly coincident solids: accept the
        # booleans only if they are consistent with inclusion-exclusion and the operand volumes.
        consistent = (union > 0 and 0 <= inter <= min(va, vb) * 1.001 and union >= max(va, vb) * 0.999
                      and abs((inter + union) - (va + vb)) <= 0.01 * (va + vb))
        if consistent:
            exact = float(inter / union)
            # ...and only if a quick sampled estimate agrees (nearly coincident solids can come back as
            # "disjoint": inter 0, union va + vb, which passes the checks above)
            ma, mb = tessellate(a), tessellate(b)
            if abs(exact - sampled_iou(ma, mb, n=20_000)) < 0.1:
                return exact
            return sampled_iou(ma, mb)
    except Exception:  # noqa: BLE001 - OCC booleans can fail on bad input
        pass
    return sampled_iou(tessellate(a), tessellate(b))


def sampled_iou(ma: trimesh.Trimesh, mb: trimesh.Trimesh, n: int = 200_000, seed: int = 0) -> float:
    lo = np.minimum(ma.bounds[0], mb.bounds[0])
    hi = np.maximum(ma.bounds[1], mb.bounds[1])
    pts = np.random.default_rng(seed).uniform(lo, hi, (n, 3))
    ia, ib = ma.contains(pts), mb.contains(pts)
    union = (ia | ib).sum()
    return float((ia & ib).sum() / union) if union else 0.0


def chamfer(pa: np.ndarray, pb: np.ndarray) -> float:
    """Symmetric mean nearest-neighbour distance (mm)."""
    da, _ = cKDTree(pb).query(pa)
    db, _ = cKDTree(pa).query(pb)
    return float(0.5 * (da.mean() + db.mean()))


def masked_chamfer(ref_pts: np.ndarray, mask: np.ndarray, agent_pts: np.ndarray) -> float:
    """One-sided distance from reference points in a region (e.g. the fracture zone) to the agent surface."""
    if mask.sum() == 0:
        return float("nan")
    d, _ = cKDTree(agent_pts).query(ref_pts[mask])
    return float(d.mean())


def mass_g(shape: cq.Shape, density_g_mm3: float) -> float:
    return float(shape.Volume() * density_g_mm3)
