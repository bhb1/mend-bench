"""Sanity-check a part definition before building tasks from it.

    mendcad check-part phys_bracket [--force-scale 1.0]

Reports: validity and mass of weak/strong; whether every interface is found on both; whether the strong
part satisfies its own envelope / keep-outs / mass cap; and FEA of weak and strong under every load case:
faces matched per region (0 = a region that misses the part), safety factors, predicted crack origin and
plane, and the force at which FEA expects the weak part to fail (safety factor 1).
"""

from __future__ import annotations

import numpy as np

from .fea import run_fea_cases
from .geometry import check_validity, mass_g
from .parts import get_part


def check_part(part_id: str, log=print) -> dict:
    part = get_part(part_id)
    weak, strong = part.weak(), part.strong()
    spec = part.task_spec(mass_g(strong, 1.24e-3))
    out = {"part_id": part_id, "problems": []}
    for name, sh in (("weak", weak), ("strong", strong)):
        v = check_validity(sh)
        log(f"{name:6s} valid={v.ok} ({v.reason}) mass={mass_g(sh, 1.24e-3):.2f} g")
        if not v.ok:
            out["problems"].append(f"{name} part invalid: {v.reason}")
    for name, faces in part.interface_faces(weak).items():
        ns = len(part.interface_faces(strong)[name])
        log(f"  interface {name:16s} weak {len(faces)} face(s), strong {ns}")
        if not faces:
            out["problems"].append(f"interface {name} not found on the weak part (check its coordinates)")
        if not ns:
            out["problems"].append(f"interface {name} missing on the strong part")

    # strong part against its own limits (the oracle must pass them)
    c = spec.constraints
    from .verifier import _keepout_solid
    bb = strong.BoundingBox()
    lo, hi = np.array([bb.xmin, bb.ymin, bb.zmin]), np.array([bb.xmax, bb.ymax, bb.zmax])
    env_ok = bool(np.all(lo >= np.array(c.envelope_lo) - c.envelope_tol) and np.all(hi <= np.array(c.envelope_hi) + c.envelope_tol))
    intr = [float(strong.intersect(_keepout_solid(k)).Volume()) for k in c.keepouts]
    wint = [float(weak.intersect(_keepout_solid(k)).Volume()) for k in c.keepouts]
    log(f"  strong: envelope ok={env_ok} (bbox {np.round(lo, 2).tolist()} .. {np.round(hi, 2).tolist()}), "
        f"keep-out intrusion mm^3 {np.round(intr, 2).tolist()}, mass cap {c.mass_cap_g} g")
    if not env_ok:
        out["problems"].append("strong part leaves the envelope")
    if any(v >= 1.0 for v in intr):
        out["problems"].append(f"strong part intrudes into keep-outs {[i for i, v in enumerate(intr) if v >= 1]}")
    if any(v >= 1.0 for v in wint):
        out["problems"].append(f"weak part intrudes into keep-outs {[i for i, v in enumerate(wint) if v >= 1]} (limits stricter than the original)")

    rw = run_fea_cases(weak, spec.load_cases, spec.material, spec.fea_mesh_size, spec.fea_exclusion)
    rs = run_fea_cases(strong, spec.load_cases, spec.material, spec.fea_mesh_size, spec.fea_exclusion)
    vis = spec.load_cases[0]
    F = float(np.linalg.norm(vis.force))
    log(f"  load case '{vis.name}': {F:.0f} N, faces matched: fixed {rw[0].n_fixed_facets}, load {rw[0].n_load_facets}")
    if rw[0].n_fixed_facets == 0 or rw[0].n_load_facets == 0:
        out["problems"].append("a support or load region matched no faces")
    for a, b in zip(rw, rs):
        log(f"  {a.load_case:16s} SF weak {a.safety_factor:5.2f}  strong {b.safety_factor:5.2f}   "
            f"weak crack at {np.round(a.crack_origin, 1).tolist()} normal {np.round(a.crack_normal, 2).tolist()}")
    lever = getattr(part, "cfg", {}).get("load_case", {}).get("lever")
    if lever:  # report the hand force on the lever, which is what gets measured
        F, what = float(lever["force_N"]), f"at the lever ({lever['height_mm']:.0f} mm up the shaft)"
    else:
        what = f"under '{vis.name}'"
    f_break = F * rw[0].safety_factor
    log(f"  FEA expects the weak part to fail at about {f_break:.0f} N "
        f"(strong part at about {F * rs[0].safety_factor:.0f} N) {what}.")
    out.update(f_break_weak=f_break, f_break_strong=F * rs[0].safety_factor,
               crack_origin=rw[0].crack_origin, crack_normal=rw[0].crack_normal,
               sf_weak=[r.safety_factor for r in rw], sf_strong=[r.safety_factor for r in rs])
    for p in out["problems"]:
        log(f"  PROBLEM: {p}")
    return out
