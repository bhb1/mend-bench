"""Synthetic fracture + virtual scanning.

Stand-in for physical break tests so the pipeline can be exercised end to end
before parts are printed. Physical scans bypass this module entirely: drop the
scanner's mesh/point-cloud files into the task's scan folder instead.

Pipeline: FEA hot spot of the weak part -> fracture plane through it, normal to
the max-principal stress direction -> split the tessellated part -> roughen the
fracture surfaces with a shared noise field (so the pieces mate) -> scan each
fragment from several viewpoints with occlusion, noise and dropouts -> place each
fragment in a random pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .geometry import tessellate


@dataclass
class ScanConfig:
    n_points_per_fragment: int = 40_000
    n_views: int = 10
    noise_mm: float = 0.05  # gaussian, along normal
    jitter_mm: float = 0.02  # isotropic
    roughness_mm: float = 0.35  # fracture-surface relief amplitude
    n_dropouts: int = 4  # small holes in coverage (specular/occluded patches)
    dropout_radius_mm: float = 1.5
    random_pose: bool = True
    seed: int = 0


@dataclass
class FractureResult:
    fragments: list[trimesh.Trimesh]  # in the mounted frame (before posing)
    plane_origin: np.ndarray
    plane_normal: np.ndarray
    scans: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (points, normals), posed
    poses: list[np.ndarray] = field(default_factory=list)  # 4x4 applied to each fragment


def _noise_field(seed: int, amplitude: float):
    """Smooth pseudo-random scalar field (sum of random sinusoids), identical for both fracture faces."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(12, 3)) * rng.uniform(0.3, 1.5, size=(12, 1))
    ph = rng.uniform(0, 2 * np.pi, 12)
    def f(x):
        return amplitude * np.sin(x @ k.T + ph).sum(1) / np.sqrt(12)
    return f


def _crack_faces(shape, o: np.ndarray, n: np.ndarray) -> list:
    """Regions of the part's cross-section in the plane (o, n), nearest the crack origin first.

    A real crack runs across the local section only. Cutting with the whole infinite plane would also
    slice through unrelated features the plane happens to cross (e.g. a base plate under a neck).
    """
    import cadquery as cq
    bb = shape.BoundingBox()
    size = 4 * bb.DiagonalLength
    plane = cq.Face.makePlane(size, size, basePnt=cq.Vector(*o), dir=cq.Vector(*n))
    faces = shape.intersect(plane).Faces()
    p = cq.Vertex.makeVertex(*o)
    return sorted(faces, key=lambda f: f.distance(p))


def _split_locally(shape, o: np.ndarray, n: np.ndarray) -> list:
    """Split along the section region nearest the origin; if that doesn't separate the part (e.g. the
    section is interrupted by holes the crack runs through), add the next-nearest regions one at a time."""
    faces = _crack_faces(shape, o, n)
    for k in range(1, min(len(faces), 8) + 1):
        tool = faces[0] if k == 1 else faces[0].fuse(*faces[1:k])
        solids = shape.split(tool).Solids()
        if len(solids) >= 2:
            return solids
    return []


def fracture(shape, origin, normal, roughness: float = 0.35, seed: int = 0) -> FractureResult:
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    noise = _noise_field(seed, roughness)
    frags = []
    solids = _split_locally(shape, o, n)
    if len(solids) >= 2:
        for sol in solids:
            part = tessellate(sol, tol=0.03)
            part = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(part.vertices, part.faces, 0.6))
            part.merge_vertices()
            v = part.vertices.copy()
            on_plane = np.abs((v - o) @ n) < 1e-3
            v[on_plane] += noise(v[on_plane])[:, None] * n
            part.vertices = v
            if part.volume > 1.0:
                frags.append(part)
        return FractureResult(frags, o, n)
    # Fallback (the local section doesn't separate the part): cut with the whole plane.
    mesh = tessellate(shape, tol=0.03)
    for sign in (1, -1):
        part = trimesh.intersections.slice_mesh_plane(mesh, sign * n, o, cap=True)
        if part is None or part.is_empty:
            continue
        part = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(part.vertices, part.faces, 0.6))
        part.merge_vertices()
        on_plane = np.abs((part.vertices - o) @ n) < 1e-4
        v = part.vertices.copy()
        v[on_plane] += noise(v[on_plane])[:, None] * n
        part.vertices = v
        for comp in part.split(only_watertight=False):
            if comp.volume > 1.0:
                frags.append(comp)
    return FractureResult(frags, o, n)


def scan_fragment(mesh: trimesh.Trimesh, cfg: ScanConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a multi-view scan: keep surface samples visible from at least one viewpoint."""
    pts, fid = trimesh.sample.sample_surface_even(mesh, cfg.n_points_per_fragment * 2, seed=int(rng.integers(1 << 31)))
    nrm = mesh.face_normals[fid]
    views = rng.normal(size=(cfg.n_views, 3))
    views /= np.linalg.norm(views, axis=1, keepdims=True)
    facing = nrm @ views.T  # (N, V)
    best = np.argmax(facing, axis=1)
    cand = facing[np.arange(len(pts)), best] > 0.15
    # Occlusion by z-buffer: per view, project a dense surface sampling onto the image plane and keep
    # points that are (within tol) the nearest surface to the camera in their pixel.
    # (Ray casting with trimesh's rtree is far too slow / memory-hungry on larger fragments.)
    occ, _ = trimesh.sample.sample_surface_even(mesh, 400_000, seed=int(rng.integers(1 << 31)))
    hit = np.ones(len(pts), bool)
    pix, tol = 0.35, 0.3
    for v in range(cfg.n_views):
        j = np.flatnonzero(cand & (best == v))
        if not len(j):
            continue
        d = views[v]
        a = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a)
        b = np.cross(d, a)
        def cells(x):
            return np.floor(np.c_[x @ a, x @ b] / pix).astype(np.int64)
        co, cp = cells(occ), cells(pts[j])
        lo = np.minimum(co.min(0), cp.min(0))
        key = lambda c: (c[:, 0] - lo[0]) * 1_000_003 + (c[:, 1] - lo[1])  # noqa: E731
        ko, kp = key(co), key(cp)
        uniq, inv = np.unique(np.r_[ko, kp], return_inverse=True)
        zmax = np.full(len(uniq), -np.inf)
        np.maximum.at(zmax, inv[:len(ko)], occ @ d)
        hit[j] = (pts[j] @ d) < zmax[inv[len(ko):]] - tol
    visible = cand & ~hit
    pts, nrm = pts[visible], nrm[visible]
    for _ in range(cfg.n_dropouts):
        c = pts[rng.integers(len(pts))]
        keep = np.linalg.norm(pts - c, axis=1) > cfg.dropout_radius_mm
        pts, nrm = pts[keep], nrm[keep]
    if len(pts) > cfg.n_points_per_fragment:
        sel = rng.choice(len(pts), cfg.n_points_per_fragment, replace=False)
        pts, nrm = pts[sel], nrm[sel]
    pts = pts + nrm * rng.normal(0, cfg.noise_mm, (len(pts), 1)) + rng.normal(0, cfg.jitter_mm, pts.shape)
    return pts, nrm


def scan_fragments(result: FractureResult, cfg: ScanConfig) -> FractureResult:
    rng = np.random.default_rng(cfg.seed)
    for frag in result.fragments:
        p, n = scan_fragment(frag, cfg, rng)
        T = np.eye(4)
        if cfg.random_pose:
            T[:3, :3] = Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix()
            T[:3, 3] = rng.uniform(-100, 100, 3)
        result.scans.append((p @ T[:3, :3].T + T[:3, 3], n @ T[:3, :3].T))
        result.poses.append(T)
    return result


def write_ply(path: Path, points: np.ndarray, normals: np.ndarray) -> None:
    """ASCII PLY point cloud with normals (readable by trimesh, Open3D, MeshLab, CloudCompare)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\nend_header\n"
    )
    with open(path, "w") as fh:
        fh.write(header)
        np.savetxt(fh, np.hstack([points, normals]), fmt="%.4f")
