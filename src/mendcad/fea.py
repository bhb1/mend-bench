"""Linear-elastic FEA: Gmsh tetra meshing + scikit-fem quadratic tetrahedra.

Design choices that keep strong-vs-agent comparisons fair:
* Same mesh size and solver settings for every geometry in a task.
* Boundary conditions are applied by *location* (Region selectors on facet
  midpoints), so they transfer to any aligned geometry that preserves the
  interfaces.
* The headline stress is a volume-weighted high percentile ("hot-spot stress"),
  computed after excluding elements near loads/supports. The raw peak at a sharp
  re-entrant corner is mesh-dependent (it grows without bound as the mesh is
  refined), so it is reported but never used for scoring.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cadquery as cq
import gmsh
import numpy as np
from scipy.spatial import cKDTree
from skfem import (Basis, ElementTetP1, ElementTetP2, ElementVector, FacetBasis, Functional, LinearForm, MeshTet,
                   asm)
from skfem.helpers import sym_grad
from skfem.models.elasticity import lame_parameters, linear_elasticity

from .spec import LoadCase, Material

HOT_SPOT_VOLUME_FRACTION = 0.005  # top 0.5 % of (non-excluded) volume


@dataclass
class FEAResult:
    load_case: str
    hot_spot_stress: float  # MPa, used for scoring
    peak_stress: float  # MPa, reported only
    safety_factor: float  # strength / hot_spot_stress
    max_displacement: float  # mm
    hot_spot_location: list[float]
    principal_direction: list[float]  # max-principal stress direction at the hot spot
    n_nodes: int
    n_elements: int
    n_fixed_facets: int
    n_load_facets: int
    ok: bool = True
    error: str = ""
    # Where a brittle part (PLA) would crack: the element with the highest tensile (max principal)
    # stress, outside the excluded zone, and the crack-plane normal (that principal direction).
    # Unlike the von Mises hot spot, this tells the tension side from the compression side.
    crack_origin: list[float] = field(default_factory=list)
    crack_normal: list[float] = field(default_factory=list)
    max_tension: float = 0.0  # MPa

    def to_dict(self) -> dict:
        return asdict(self)


def mesh_shape(shape: cq.Shape, mesh_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedralize a solid with Gmsh. Returns (points (N,3), tets (M,4))."""
    with tempfile.TemporaryDirectory() as td:
        step = Path(td) / "part.step"
        cq.exporters.export(shape, str(step), exportType="STEP")
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            gmsh.model.occ.importShapes(str(step))
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
            gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size / 4)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.model.mesh.generate(3)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            etypes, _, enodes = gmsh.model.mesh.getElements(dim=3)
        finally:
            gmsh.finalize()
    pts = coords.reshape(-1, 3)
    idx = np.full(int(tags.max()) + 1, -1)
    idx[tags.astype(int)] = np.arange(len(tags))
    tets = [idx[enodes[i].astype(int)].reshape(-1, 4) for i, et in enumerate(etypes) if et == 4]
    if not tets:
        raise RuntimeError("gmsh produced no tetrahedra")
    tets = np.vstack(tets)
    used = np.unique(tets)  # drop orphan nodes (e.g. from surface-only geometry)
    remap = np.full(len(pts), -1)
    remap[used] = np.arange(len(used))
    return pts[used], remap[tets]


def _factorize(A):
    """Return solve(b) for a symmetric positive-definite sparse matrix.

    Tries MKL Pardiso (x86; fastest, multithreaded), then CHOLMOD via cholespy, then SciPy's SuperLU.
    All give the same solution to ~1e-10; only speed differs.
    """
    import scipy.sparse as sp
    try:
        import pypardiso  # noqa: F401
        solver = pypardiso.PyPardisoSolver(mtype=2)  # real symmetric positive definite
        Au = sp.triu(A, format="csr")
        solver.factorize(Au)
        return lambda b: solver.solve(Au, b), "pardiso"
    except Exception:  # noqa: BLE001 - not installed / not available on this platform
        pass
    try:
        from cholespy import CholeskySolverD, MatrixType
        coo = A.tocoo()
        ch = CholeskySolverD(A.shape[0], coo.row.astype(np.int32), coo.col.astype(np.int32),
                             coo.data.astype(np.float64), MatrixType.COO)
        def _solve(b):
            x = np.zeros_like(b, dtype=np.float64)
            ch.solve(np.ascontiguousarray(b, dtype=np.float64), x)
            return x
        return _solve, "cholmod"
    except Exception:  # noqa: BLE001
        pass
    from scipy.sparse.linalg import splu
    lu = splu(A.tocsc())
    return lu.solve, "superlu"


def run_fea(shape: cq.Shape, load_case: LoadCase, material: Material, mesh_size: float,
            exclusion: float) -> FEAResult:
    return run_fea_cases(shape, [load_case], material, mesh_size, exclusion)[0]


def run_fea_cases(shape: cq.Shape, load_cases: list[LoadCase], material: Material, mesh_size: float,
                  exclusion: float) -> list[FEAResult]:
    """Solve several load cases on one geometry.

    The mesh and stiffness matrix are built once, and the matrix is factorized once per distinct
    set of supports (fixed + roller regions). Cases that differ only in their force share a
    factorization, so each extra case costs one cheap triangular solve.
    """
    pts, tets = mesh_shape(shape, mesh_size)
    m = MeshTet(pts.T.copy(), tets.T.copy())
    elem = ElementVector(ElementTetP2())
    ib = Basis(m, elem, intorder=2)
    lam, mu = lame_parameters(material.E, material.nu)
    K = None
    factor_cache: dict[str, tuple] = {}
    centroids = m.p[:, m.t].mean(axis=1).T
    vols = _tet_volumes(m)

    def select(regions):
        if not regions:
            return np.array([], dtype=int)
        fn = lambda x: np.any([r.contains(x) for r in regions], axis=0)  # noqa: E731
        return m.facets_satisfying(fn, boundaries_only=True)

    results = []
    for load_case in load_cases:
        fixed, loaded = select(load_case.fixed), select(load_case.load)
        base = dict(load_case=load_case.name, n_nodes=m.p.shape[1], n_elements=m.t.shape[1],
                    n_fixed_facets=len(fixed), n_load_facets=len(loaded))
        if len(fixed) == 0 or len(loaded) == 0:
            msg = "no facets matched the fixed region" if len(fixed) == 0 else "no facets matched the load region"
            results.append(FEAResult(hot_spot_stress=float("inf"), peak_stress=float("inf"), safety_factor=0.0,
                                     max_displacement=float("inf"), hot_spot_location=[], principal_direction=[],
                                     ok=False, error=msg, **base))
            continue
        if K is None:
            K = asm(linear_elasticity(lam, mu), ib)

        roller_facets = [select([region]) for region, _ in load_case.rollers]
        D = [ib.get_dofs(fixed).all()]
        for rf, (_, comp) in zip(roller_facets, load_case.rollers):
            if len(rf):
                D.append(ib.get_dofs(rf).all([f"u^{comp + 1}"]))
        D = np.unique(np.concatenate(D))
        key = D.tobytes()
        if key not in factor_cache:
            I = np.setdiff1d(np.arange(K.shape[0]), D)
            solve_I, backend = _factorize(K[I][:, I].tocsr())
            factor_cache[key] = (I, solve_I)
        I, solve_I = factor_cache[key]

        # Load groups: the main (load regions, force) plus any extra simultaneous ones (e.g. the two
        # bearing zones of a shaft used as a lever). Each group's force is spread uniformly over its faces.
        groups = [(loaded, load_case.force)] + [(select(regs), frc) for regs, frc in load_case.extra_loads]
        f = np.zeros(K.shape[0])
        for g_facets, g_force in groups:
            if len(g_facets) == 0:
                continue
            area = asm(Functional(lambda w: 1.0 + 0 * w.x[0]), FacetBasis(m, ElementTetP1(), facets=g_facets))
            trac = np.asarray(g_force, float) / area

            @LinearForm
            def traction(v, w, trac=trac):
                return trac[0] * v[0] + trac[1] * v[1] + trac[2] * v[2]

            f += asm(traction, FacetBasis(m, elem, facets=g_facets, intorder=3))
        loaded = np.concatenate([g for g, _ in groups])
        u = np.zeros(K.shape[0])
        u[I] = solve_I(f[I])

        # stresses at quadrature points
        eps = sym_grad(ib.interpolate(u))  # (3, 3, nel, nqp)
        tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
        sig = 2 * mu * eps + lam * tr * np.eye(3)[:, :, None, None]
        vm = np.sqrt(0.5 * ((sig[0, 0] - sig[1, 1]) ** 2 + (sig[1, 1] - sig[2, 2]) ** 2 + (sig[2, 2] - sig[0, 0]) ** 2)
                     + 3 * (sig[0, 1] ** 2 + sig[1, 2] ** 2 + sig[0, 2] ** 2))
        vm_el = vm.max(axis=1)

        # exclude elements near supports and load application
        bc_pts = m.p[:, m.facets[:, np.concatenate([fixed, loaded, *roller_facets])]].mean(axis=1).T
        dist, _ = cKDTree(bc_pts).query(centroids)
        keep = dist > exclusion
        if not keep.any():
            keep[:] = True
        order = np.argsort(-vm_el[keep])
        v_sorted = vols[keep][order]
        cum = np.cumsum(v_sorted) / v_sorted.sum()
        k = int(np.searchsorted(cum, HOT_SPOT_VOLUME_FRACTION))
        hot = float(vm_el[keep][order][k])
        hot_el = np.flatnonzero(keep)[order[0]]

        s_hot = sig[:, :, hot_el, :].mean(axis=-1)
        w, vecs = np.linalg.eigh(s_hot)
        pdir = vecs[:, int(np.argmax(w))]

        # tensile hot spot (brittle crack origin)
        s_el = sig.mean(axis=-1)  # (3, 3, nel) element-average stress
        w_all = np.linalg.eigvalsh(np.moveaxis(s_el, (0, 1), (-2, -1)))  # (nel, 3) ascending
        s1 = np.where(keep, w_all[:, -1], -np.inf)
        crack_el = int(np.argmax(s1))
        # Crack-plane normal: tensile direction of the stress averaged over elements within 3 mm of the
        # origin (a single corner element is dominated by the local stress raiser and tilts the plane).
        near = keep & (np.linalg.norm(centroids - centroids[crack_el], axis=1) < 3.0)
        s_avg = (s_el[:, :, near] * vols[near]).sum(-1) / vols[near].sum()
        wc, vc = np.linalg.eigh(s_avg)
        crack_n = vc[:, int(np.argmax(wc))]

        max_disp = float(np.linalg.norm(u[ib.nodal_dofs], axis=0).max())  # nodal_dofs: (3, n_vertices)
        results.append(FEAResult(hot_spot_stress=hot, peak_stress=float(vm_el.max()),
                                 safety_factor=float(material.strength / hot) if hot > 0 else float("inf"),
                                 max_displacement=max_disp, hot_spot_location=centroids[hot_el].tolist(),
                                 principal_direction=pdir.tolist(), crack_origin=centroids[crack_el].tolist(),
                                 crack_normal=crack_n.tolist(), max_tension=float(w_all[crack_el, -1]), **base))
    return results


def _tet_volumes(m: MeshTet) -> np.ndarray:
    p = m.p[:, m.t]  # (3, 4, nel)
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    return np.abs(np.einsum("ij,ij->j", a, np.cross(b, c, axis=0))) / 6.0
