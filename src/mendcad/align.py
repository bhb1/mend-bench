"""Rigid registration of an agent's part to the ground-truth frame.

Agents work from scans in arbitrary poses, so the verifier cannot assume the
output is in the mounted frame. We register surface samples with a global
search over the 24 proper axis permutations of the PCA frames, refined by
trimmed point-to-point ICP. Trimming makes it tolerant to the extra material a
reinforced part adds (ribs, fillets, thicker plates).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Alignment:
    T: np.ndarray  # 4x4, maps candidate -> reference frame
    rms: float  # trimmed RMS residual (mm)
    inlier_fraction: float


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimizing ||R a + t - b||."""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - R @ ca


def _signed_perms() -> list[np.ndarray]:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            M[range(3), perm] = signs
            out.append(M)
    # All 48 signed permutations. The PCA frames themselves may be improper (det = -1), so
    # handedness is filtered on the composed rotation in register(), which leaves exactly 24.
    return out


def icp(src: np.ndarray, ref_tree: cKDTree, ref: np.ndarray, R: np.ndarray, t: np.ndarray,
        iters: int = 40, trim: float = 0.85) -> tuple[np.ndarray, np.ndarray, float]:
    for _ in range(iters):
        moved = src @ R.T + t
        d, j = ref_tree.query(moved)
        keep = d <= np.quantile(d, trim)
        R_new, t_new = _kabsch(src[keep], ref[j[keep]])
        if np.allclose(R_new, R, atol=1e-7) and np.allclose(t_new, t, atol=1e-6):
            R, t = R_new, t_new
            break
        R, t = R_new, t_new
    d, _ = ref_tree.query(src @ R.T + t)
    keep = d <= np.quantile(d, trim)
    return R, t, float(np.sqrt((d[keep] ** 2).mean()))


def _rotvec(w: np.ndarray) -> np.ndarray:
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def icp_point_to_plane(src, ref_tree, ref, ref_n, R, t, iters: int = 30, trim: float = 0.9):
    """Trimmed point-to-plane ICP: much tighter than point-to-point when the two point sets are sampled
    independently, and it resolves weakly constrained rotations (e.g. about a round part's axis)."""
    for _ in range(iters):
        moved = src @ R.T + t
        d, j = ref_tree.query(moved)
        keep = d <= np.quantile(d, trim)
        p, q, n = moved[keep], ref[j[keep]], ref_n[j[keep]]
        A = np.c_[np.cross(p, n), n]
        b = ((q - p) * n).sum(1)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        dR = _rotvec(x[:3])
        R, t = dR @ R, dR @ t + x[3:]
        if np.linalg.norm(x) < 1e-7:
            break
    d, _ = ref_tree.query(src @ R.T + t)
    keep = d <= np.quantile(d, trim)
    return R, t, float(np.sqrt((d[keep] ** 2).mean()))


def register(candidate_pts: np.ndarray, reference_pts: np.ndarray, trim: float = 0.85,
             reference_normals: np.ndarray | None = None) -> Alignment:
    """Find T mapping candidate points onto reference points. With reference normals, the fit is
    finished with point-to-plane ICP."""
    ref_tree = cKDTree(reference_pts)
    cc, rc = candidate_pts.mean(0), reference_pts.mean(0)
    _, _, Vc = np.linalg.svd(candidate_pts - cc, full_matrices=False)
    _, _, Vr = np.linalg.svd(reference_pts - rc, full_matrices=False)
    sub = candidate_pts[np.random.default_rng(0).choice(len(candidate_pts), min(1500, len(candidate_pts)), replace=False)]

    # Seeds: the 24 proper PCA-axis permutations. When two principal extents are nearly equal (a round or
    # square part), PCA doesn't fix the rotation about the third axis, so also spin each seed about it.
    _, sr, _ = np.linalg.svd(reference_pts - rc, full_matrices=False)
    spins = [np.eye(3)]
    spin_axes = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
        if sr[j] / sr[i] > 0.9 if sr[i] >= sr[j] else sr[i] / sr[j] > 0.9:
            ax = Vr[k]
            spin_axes.append(ax)
            for deg in range(15, 360, 15):
                a = np.radians(deg)
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                spins.append(np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)
    seeds = []
    for P in _signed_perms():
        R0 = Vr.T @ P @ Vc
        if np.linalg.det(R0) < 0:
            continue
        for S in spins:
            R1 = S @ R0
            R, t, rms = icp(sub, ref_tree, reference_pts, R1, rc - R1 @ cc, iters=15, trim=trim)
            seeds.append((rms, R, t))
    seeds.sort(key=lambda s: s[0])
    # Refine the best few fully: near-symmetric parts can have several almost-equal coarse fits.
    best = None
    for _, R, t in seeds[:6]:
        R, t, rms = icp(candidate_pts, ref_tree, reference_pts, R, t, iters=60, trim=trim)
        # Final polish with light trimming so good fits aren't biased by discarding valid points.
        R, t, rms = icp(candidate_pts, ref_tree, reference_pts, R, t, iters=30, trim=max(trim, 0.97))
        if best is None or rms < best[2]:
            best = (R, t, rms)
    R, t, rms = best

    def finish(R, t):
        if reference_normals is not None:
            return icp_point_to_plane(candidate_pts, ref_tree, reference_pts, reference_normals, R, t,
                                      trim=max(trim, 0.9))
        return icp(candidate_pts, ref_tree, reference_pts, R, t, iters=30, trim=max(trim, 0.97))

    R, t, rms = finish(R, t)

    def fit(R, t, pts):
        """Untrimmed, capped mean distance: the feature that decides a near-symmetric fit (a keyway) is a
        small share of the surface, and any trimming would discard exactly those points."""
        moved = pts @ R.T + t
        d, j = ref_tree.query(moved)
        if reference_normals is not None:
            d = np.abs(np.einsum("ij,ij->i", moved - reference_pts[j], reference_normals[j]))
        return float(np.mean(np.minimum(d, 2.0)))

    # About a weakly constrained (spin) axis the coarse search above (few points, point-to-point, trimmed)
    # can't see a small deciding feature: the fit may sit a few degrees off or at a bolt-pattern symmetry.
    # Restart the fine fit from every 15 degrees about each spin axis (through the reference centroid) and
    # keep the best by the untrimmed fit. The PCA axis can be tilted several degrees from the true symmetry
    # axis, so each start is refined rather than scored as is.
    best_fit = fit(R, t, candidate_pts)
    R0, t0 = R, t
    for ax in spin_axes:
        for deg in range(15, 360, 15):
            S = _rotvec(np.radians(deg) * ax)
            R1, t1, r1 = finish(S @ R0, S @ (t0 - rc) + rc)
            f1 = fit(R1, t1, candidate_pts)
            if f1 < best_fit - 1e-6:
                R, t, rms, best_fit = R1, t1, r1, f1
    d, _ = ref_tree.query(candidate_pts @ R.T + t)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return Alignment(T, rms, float((d < 0.5).mean()))


def self_symmetries(pts: np.ndarray, normals: np.ndarray, tol: float = 0.01, max_n: int = 24) -> list[np.ndarray]:
    """Proper rigid symmetries of a shape: 4x4 transforms S (not the identity) that map the sampled surface
    onto itself, e.g. a 180-degree turn of a part that is the same both ways round, or a bolt-circle turn.

    A registration cannot tell such poses apart, so anything scored in the part's frame (loads, cracks)
    has to consider each of them. Found by fitting the shape to itself from every PCA-axis and spin seed
    and keeping fits that leave at most `tol` of the points more than 0.5 mm off the surface."""
    tree = cKDTree(pts)
    c = pts.mean(0)
    _, sv, V = np.linalg.svd(pts - c, full_matrices=False)
    sub = pts[np.random.default_rng(3).choice(len(pts), min(2000, len(pts)), replace=False)]

    def off(R, t):
        """Share of points more than 0.5 mm off the surface: a true symmetry leaves only sampling noise
        (~0.3%), a small asymmetric feature such as a keyway leaves a few percent."""
        m = sub @ R.T + t
        d, j = tree.query(m)
        return float(np.mean(np.abs(np.einsum("ij,ij->i", m - pts[j], normals[j])) > 0.5))

    spins = [np.eye(3)]
    for i, j, k in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
        if (sv[j] / sv[i] if sv[i] >= sv[j] else sv[i] / sv[j]) > 0.9:
            spins += [_rotvec(np.radians(d) * V[k]) for d in range(15, 360, 15)]
    found: list[np.ndarray] = []
    for P in _signed_perms():
        R0 = V.T @ P @ V
        if np.linalg.det(R0) < 0:
            continue
        for S in spins:
            R1 = S @ R0
            R, t, _ = icp(sub, tree, pts, R1, c - R1 @ c, iters=20, trim=0.9)
            R, t, _ = icp_point_to_plane(sub, tree, pts, normals, R, t, iters=15, trim=0.95)
            if off(R, t) > tol:
                continue
            ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            if ang < 5:
                continue
            if any(np.degrees(np.arccos(np.clip((np.trace(R @ F[:3, :3].T) - 1) / 2, -1, 1))) < 5 for F in found):
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t
            found.append(T)
            if len(found) >= max_n:
                return found
    return found
