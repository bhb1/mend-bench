"""Score an agent's outputs against hidden ground truth.

Inputs (hidden dir, never visible to the agent):
    weak.step         ground truth for the restore stage (the part as designed)
    strong.step       reference reinforcement (defines the strength target)
    spec.json         full TaskSpec, including hidden load cases
    interfaces.json   sampled mating-interface points (from weak.step)
    reference.json    precomputed FEA of weak/strong, masses, fracture plane

Agent outputs (output dir):
    restored.step     required
    reinforced.step   required
    loads.json        inferred service load {"load_cases": [{fixed, load, force, rollers}]}, restored.step frame
                      (required when load_info="infer"; scored whenever present)
    diagnosis.json    optional {"failure_location": [x,y,z] (restored.step frame), "cause": str}

Scores:
    restore        = valid * (0.5 * IoU + 0.5 * interface pass rate)
    reinforce      = gates_pass * mean_over_TRUE_load_cases(min(1, SF_agent / SF_strong))
    load_inference = mean(supports, load location, force direction, fracture consistency)
    mendscore      = restore * reinforce   (wrong load inference already costs reinforce points,
                                            because reinforcement is checked against the true loads)
"""

from __future__ import annotations

import json
import math
import traceback
from pathlib import Path

import cadquery as cq
import numpy as np

from .align import register, self_symmetries
from .fea import run_fea, run_fea_cases
from .geometry import (boolean_iou, chamfer, check_validity, load_step, mass_g, masked_chamfer, sample_surface,
                       single_solid, tessellate, transform_shape)
from .interfaces import check_interfaces, load_interfaces
from .spec import TaskSpec

N_SAMPLES = 8000


class GroundTruth:
    def __init__(self, hidden_dir: Path):
        hidden_dir = Path(hidden_dir)
        self.spec = TaskSpec.from_json(hidden_dir / "spec.json")
        self.weak = single_solid(load_step(hidden_dir / "weak.step"))
        self.interfaces = load_interfaces(hidden_dir / "interfaces.json")
        self.ref = json.loads((hidden_dir / "reference.json").read_text())
        self.weak_mesh = tessellate(self.weak)
        self.weak_pts, self.weak_nrm = sample_surface(self.weak_mesh, N_SAMPLES, seed=1)
        self._symmetries = None

    @property
    def symmetries(self) -> list[np.ndarray]:
        """Rigid turns that map the weak part onto itself (see align.self_symmetries)."""
        if self._symmetries is None:
            self._symmetries = self_symmetries(self.weak_pts, self.weak_nrm)
        return self._symmetries


# --------------------------------------------------------------------------- stages
def _load_candidate(path: Path) -> tuple[cq.Shape | None, dict]:
    if not path.exists():
        return None, {"valid": False, "reason": f"missing {path.name}"}
    try:
        shape = load_step(path)
    except Exception as e:  # noqa: BLE001
        return None, {"valid": False, "reason": f"could not read STEP: {e}"}
    v = check_validity(shape)
    if not v.ok:
        return None, {"valid": False, "reason": v.reason}
    return single_solid(shape), {"valid": True, "reason": "ok"}


def score_restore(gt: GroundTruth, path: Path) -> tuple[dict, np.ndarray | None]:
    shape, rep = _load_candidate(path)
    if shape is None:
        return {**rep, "score": 0.0}, None
    mesh = tessellate(shape)
    pts, _ = sample_surface(mesh, N_SAMPLES, seed=2)
    al = register(pts, gt.weak_pts, reference_normals=gt.weak_nrm)
    aligned = transform_shape(shape, al.T)
    amesh = tessellate(aligned)
    apts = pts @ al.T[:3, :3].T + al.T[:3, 3]

    iou = boolean_iou(aligned, gt.weak)
    cd = chamfer(apts, gt.weak_pts)
    plane_o = np.array(gt.ref["fracture"]["origin"])
    plane_n = np.array(gt.ref["fracture"]["normal"])
    zone = np.abs((gt.weak_pts - plane_o) @ plane_n) < gt.ref["fracture"]["zone_halfwidth"]
    cd_zone = masked_chamfer(gt.weak_pts, zone, apts)
    ifc = check_interfaces(amesh, gt.interfaces)
    score = 0.5 * iou + 0.5 * ifc["mean_pass_rate"]
    return {
        **rep, "score": round(score, 4), "iou": round(iou, 4), "chamfer_mm": round(cd, 4),
        "fracture_zone_chamfer_mm": round(cd_zone, 4), "interfaces": ifc,
        "volume_ratio": round(aligned.Volume() / gt.weak.Volume(), 4),
        "alignment_rms_mm": round(al.rms, 4),
    }, al.T


def _keepout_solid(k) -> cq.Solid:
    if k.kind == "box":
        return cq.Solid.makeBox(*(np.array(k.hi) - np.array(k.lo)), pnt=cq.Vector(*k.lo))
    if k.kind == "cylinder":
        a = np.asarray(k.axis, float) / np.linalg.norm(k.axis)
        base = np.asarray(k.center, float) - a * k.half_length
        return cq.Solid.makeCylinder(k.radius, 2 * k.half_length, cq.Vector(*base), cq.Vector(*a))
    raise ValueError(f"unsupported keep-out kind {k.kind}")


def _check_constraints(gt: GroundTruth, shape: cq.Shape) -> dict:
    c = gt.spec.constraints
    bb = shape.BoundingBox()
    lo, hi = np.array([bb.xmin, bb.ymin, bb.zmin]), np.array([bb.xmax, bb.ymax, bb.zmax])
    env_ok = bool(np.all(lo >= np.array(c.envelope_lo) - c.envelope_tol) and np.all(hi <= np.array(c.envelope_hi) + c.envelope_tol))
    keepout_vol = []
    for k in c.keepouts:
        try:
            keepout_vol.append(float(shape.intersect(_keepout_solid(k)).Volume()))
        except Exception:  # noqa: BLE001
            keepout_vol.append(float("nan"))
    keep_ok = all(v < 1.0 for v in keepout_vol)  # < 1 mm^3 intrusion tolerated
    mass = mass_g(shape, gt.spec.material.density)
    mass_ok = c.mass_cap_g is None or mass <= c.mass_cap_g
    return {
        "envelope_ok": env_ok, "bbox": [lo.round(3).tolist(), hi.round(3).tolist()],
        "keepouts_ok": keep_ok, "keepout_intrusion_mm3": [round(v, 3) for v in keepout_vol],
        "mass_ok": bool(mass_ok), "mass_g": round(mass, 3), "mass_cap_g": c.mass_cap_g,
    }


def score_reinforce(gt: GroundTruth, path: Path, T_restored: np.ndarray | None) -> dict:
    shape, rep = _load_candidate(path)
    if shape is None:
        return {**rep, "score": 0.0}
    mesh = tessellate(shape)
    pts, _ = sample_surface(mesh, N_SAMPLES, seed=3)

    # Candidate alignments: the restored part's transform (agents are asked to keep one frame)
    # and an independent trimmed registration. Keep whichever preserves interfaces best.
    candidates = []
    if T_restored is not None:
        candidates.append(("restored_frame", T_restored))
    candidates.append(("independent", register(pts, gt.weak_pts, trim=0.7, reference_normals=gt.weak_nrm).T))
    best = None
    for name, T in candidates:
        aligned = transform_shape(shape, T)
        ifc = check_interfaces(tessellate(aligned), gt.interfaces)
        key = (ifc["mean_pass_rate"],)
        if best is None or key > best[0]:
            best = (key, name, aligned, ifc)
    _, align_name, aligned, ifc = best

    cons = _check_constraints(gt, aligned)
    gates = {"interfaces_ok": ifc["all_ok"], "envelope_ok": cons["envelope_ok"],
             "keepouts_ok": cons["keepouts_ok"], "mass_ok": cons["mass_ok"]}
    out = {**rep, "alignment": align_name, "interfaces": ifc, "constraints": cons, "gates": gates}
    if not all(gates.values()):
        failed = [k for k, v in gates.items() if not v]
        return {**out, "score": 0.0, "reason": f"gate(s) failed: {failed}"}

    spec, ratios, fea = gt.spec, [], {}
    results = run_fea_cases(aligned, spec.load_cases, spec.material, spec.fea_mesh_size, spec.fea_exclusion)
    for lc, r in zip(spec.load_cases, results):
        sf_strong = gt.ref["strong_fea"][lc.name]["safety_factor"]
        ratio = min(1.0, r.safety_factor / sf_strong) if r.ok else 0.0
        ratios.append(ratio)
        fea[lc.name] = {"safety_factor": round(r.safety_factor, 3), "strong_safety_factor": round(sf_strong, 3),
                        "weak_safety_factor": round(gt.ref["weak_fea"][lc.name]["safety_factor"], 3),
                        "ratio_to_strong": round(ratio, 4), "hot_spot_stress_mpa": round(r.hot_spot_stress, 2),
                        "hidden": lc.hidden, "ok": r.ok, "error": r.error}
    survives = all(v["safety_factor"] >= 1.0 for v in fea.values())
    mass_strong = gt.ref["strong_mass_g"]
    sf_min = min(v["safety_factor"] for v in fea.values())
    sf_min_strong = min(v["strong_safety_factor"] for v in fea.values())
    efficiency = (sf_min / cons["mass_g"]) / (sf_min_strong / mass_strong)
    return {**out, "score": round(float(np.mean(ratios)), 4), "fea": fea, "survives_all_loads": survives,
            "efficiency_vs_strong": round(efficiency, 4)}


def _dist_score(d: float, full: float = 5.0, zero: float = 20.0) -> float:
    """1 within `full` mm, falling linearly to 0 at `zero` mm."""
    return 1.0 if d <= full else max(0.0, 1.0 - (d - full) / (zero - full))


def _dist_to_region(p: np.ndarray, r) -> float:
    """Distance from a point to a ground-truth region's 'location' (hole axis segment, box, or sphere centre)."""
    if r.kind == "cylinder":
        a = np.asarray(r.axis, float) / np.linalg.norm(r.axis)
        d = p - np.asarray(r.center, float)
        s = np.clip(d @ a, -r.half_length, r.half_length)
        return float(np.linalg.norm(d - s * a))
    if r.kind == "box":
        return float(np.linalg.norm(np.maximum(0, np.maximum(np.asarray(r.lo) - p, p - np.asarray(r.hi)))))
    return float(np.linalg.norm(p - np.asarray(r.center, float)))


def _match_score(agent_pts: list[np.ndarray], true_regions) -> dict:
    """Recall: every true region has an agent point near it. Precision: every agent point is near a true region."""
    if not agent_pts:
        return {"score": 0.0, "recall": 0.0, "precision": 0.0}
    recall = float(np.mean([_dist_score(min(_dist_to_region(p, r) for p in agent_pts)) for r in true_regions]))
    precision = float(np.mean([_dist_score(min(_dist_to_region(p, r) for r in true_regions)) for p in agent_pts]))
    return {"score": round(0.5 * (recall + precision), 4), "recall": round(recall, 4), "precision": round(precision, 4)}


def _contact_score(gt: GroundTruth, agent_rollers, true_rollers, T_restored: np.ndarray) -> dict:
    """Compare contact supports by the surface they select on the true weak part.

    recall:    share of the true contact area that the agent's rollers cover, with the same blocked direction
    precision: share of the agent's roller area that lies on the same face as the true contact, or within
               3 mm of it (for a contact that isn't flat)
    A roller over a whole face that includes the true contact patch is a fair model and scores well;
    one on a different face, or along a different axis, scores 0.
    """
    if not true_rollers:
        ok = not agent_rollers
        return {"score": 1.0 if ok else 0.0, "recall": 1.0, "precision": 1.0 if ok else 0.0}
    if not agent_rollers:
        return {"score": 0.0, "recall": 0.0, "precision": 0.0}
    mesh = gt.weak_mesh
    c, nrm, area = mesh.triangles_center.T, mesh.face_normals, mesh.area_faces
    R = T_restored[:3, :3]

    def facets(region, axis):
        return region.contains(c) & (np.abs(nrm @ axis) > 0.9)

    true_sel, true_axes = np.zeros(len(area), bool), []
    for reg, comp in true_rollers:
        e = np.eye(3)[comp]
        true_sel |= facets(reg, e)
        true_axes.append(e)
    covered, agent_area, on_face = np.zeros(len(area), bool), 0.0, 0.0
    p0 = c[:, true_sel].mean(1) if true_sel.any() else None
    # a contact that isn't flat (a roller on a hole) has no single plane: also count agent area that lies
    # within 3 mm of the true contact surface
    from scipy.spatial import cKDTree
    near_tree = cKDTree(c[:, true_sel].T) if true_sel.any() else None
    for reg, comp in agent_rollers:
        e = R[:, comp]
        sel = facets(reg.transformed(T_restored), e)
        agent_area += area[sel].sum()
        same_axis = any(abs(e @ ea) > 0.9 for ea in true_axes)
        if same_axis:
            covered |= sel
            if p0 is not None:
                ea = max(true_axes, key=lambda v: abs(e @ v))
                flat = np.abs((c.T - p0) @ ea) < 1.0
                near = near_tree.query(c.T)[0] < 3.0
                on_face += area[sel & (flat | near)].sum()
    recall = float(area[covered & true_sel].sum() / max(area[true_sel].sum(), 1e-9))
    precision = float(on_face / agent_area) if agent_area > 0 else 0.0
    return {"score": round(recall * (0.5 + 0.5 * precision), 4), "recall": round(recall, 4), "precision": round(precision, 4)}


def score_loads(gt: GroundTruth, path: Path, T_restored: np.ndarray | None) -> dict:
    """Score the agent's inferred service load (loads.json, in the restored.step frame)."""
    from .spec import LoadCase, load_cases_from_dict

    if not path.exists():
        return {"provided": False, "score": 0.0}
    try:
        agent = load_cases_from_dict(json.loads(path.read_text()))[0]
    except Exception as e:  # noqa: BLE001
        return {"provided": True, "score": 0.0, "error": f"unreadable loads.json: {e}"}
    if T_restored is None:
        return {"provided": True, "score": 0.0, "error": "no valid restored.step to define the frame"}
    if not agent.fixed or not agent.load or np.linalg.norm(agent.force) == 0:
        return {"provided": True, "score": 0.0, "error": "need >=1 fixed region, >=1 load region and a nonzero force"}

    R, t = T_restored[:3, :3], T_restored[:3, 3]
    true = gt.spec.visible_load_cases()[0]
    supports = _match_score([R @ r.center_point() + t for r in agent.fixed], true.fixed)
    location = _match_score([R @ r.center_point() + t for r in agent.load], true.load)
    f_agent = R @ np.asarray(agent.force, float)
    f_true = np.asarray(true.force, float)
    angle = float(np.degrees(np.arccos(np.clip(f_agent @ f_true / (np.linalg.norm(f_agent) * np.linalg.norm(f_true)), -1, 1))))
    direction = 1.0 if angle <= 15 else max(0.0, 1 - (angle - 15) / 45)
    # Magnitude: only roughly knowable (it was enough to break the part), so full marks within 2x.
    ratio = float(np.linalg.norm(f_agent) / np.linalg.norm(f_true))
    lr = abs(np.log(ratio))
    magnitude = 1.0 if lr <= np.log(2) else max(0.0, 1 - (lr - np.log(2)) / np.log(2))
    # Contact (roller) supports: must be present where the part bears on something, absent otherwise.
    contact = _contact_score(gt, agent.rollers, true.rollers, T_restored)

    # Physical consistency: does the inferred load break the true weak part where, and along the plane, it broke?
    # Solved in the agent's own frame (true weak part moved there), so rollers stay aligned with the agent's
    # axes whatever pose the agent worked in; the predicted crack is then mapped back.
    weak_in_agent = transform_shape(gt.weak, np.linalg.inv(T_restored))
    k = np.linalg.norm(f_true) / np.linalg.norm(agent.force)  # every agent force scaled to the true magnitude
    case = LoadCase("inferred", agent.fixed, agent.load, (np.asarray(agent.force, float) * k).tolist(),
                    rollers=agent.rollers,
                    extra_loads=[(regs, (np.asarray(frc, float) * k).tolist()) for regs, frc in agent.extra_loads])
    r = run_fea(weak_in_agent, case, gt.spec.material, gt.spec.fea_mesh_size, gt.spec.fea_exclusion)
    if r.ok:
        r.crack_origin = (R @ np.asarray(r.crack_origin, float) + t).tolist()
        r.crack_normal = (R @ np.asarray(r.crack_normal, float)).tolist()
    d_frac = plane_deg = float("nan")
    consistency = 0.0
    if r.ok:
        d_frac = float(np.linalg.norm(np.asarray(r.crack_origin) - np.asarray(gt.ref["fracture"]["origin"])))
        n_true = np.asarray(gt.ref["fracture"]["normal"], float)
        n_pred = np.asarray(r.crack_normal, float)
        cosang = abs(n_true @ n_pred) / (np.linalg.norm(n_true) * np.linalg.norm(n_pred))
        plane_deg = float(np.degrees(np.arccos(np.clip(cosang, 0, 1))))
        plane = 1.0 if plane_deg <= 20 else max(0.0, 1 - (plane_deg - 20) / 40)
        # Tighter than the location scores: on a small part the wrong side of a neck can be under 10 mm away.
        consistency = _dist_score(d_frac, full=3.0, zero=10.0) * plane
    score = float(np.mean([supports["score"], contact["score"], location["score"], direction, magnitude, consistency]))
    return {
        "provided": True, "score": round(score, 4),
        "supports": supports, "contact": contact, "load_location": location,
        "direction": {"score": round(direction, 4), "angle_deg": round(angle, 2)},
        "magnitude": {"score": round(magnitude, 4), "ratio_to_true": round(ratio, 3)},
        "fracture_consistency": {"score": round(consistency, 4), "predicted_vs_actual_break_mm": round(d_frac, 2),
                                 "crack_plane_angle_deg": round(plane_deg, 1),
                                 "weak_part_safety_factor_under_inferred_load": round(r.safety_factor, 3) if r.ok else None,
                                 "fea_error": r.error},
    }


def score_diagnosis(gt: GroundTruth, path: Path, T_restored: np.ndarray | None) -> dict:
    if not path.exists():
        return {"provided": False}
    try:
        d = json.loads(path.read_text())
        loc = np.asarray(d["failure_location"], float)
    except Exception as e:  # noqa: BLE001
        return {"provided": True, "error": f"unreadable diagnosis.json: {e}"}
    if T_restored is None:
        return {"provided": True, "error": "no valid restored.step to define the frame"}
    p = T_restored[:3, :3] @ loc + T_restored[:3, 3]
    dist = float(np.linalg.norm(p - np.array(gt.ref["failure_location"])))
    score = 1.0 if dist <= 5 else max(0.0, 1 - (dist - 5) / 15)
    return {"provided": True, "distance_mm": round(dist, 3), "score": round(score, 4), "cause": d.get("cause")}


# --------------------------------------------------------------------------- entry
def verify(hidden_dir: Path, output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    gt = GroundTruth(hidden_dir)
    report: dict = {"part_id": gt.spec.part_id}
    try:
        restore, T = score_restore(gt, output_dir / "restored.step")
        report["restore"] = restore
        loads = None
        if T is not None and gt.symmetries:
            # The part looks the same in several poses, so registration alone can't say which one the agent
            # meant. Its loads say: keep the pose they agree with best (without loads, the best reinforce).
            poses = [T] + [S @ T for S in gt.symmetries]
            if (output_dir / "loads.json").exists():
                scored = [score_loads(gt, output_dir / "loads.json", P) for P in poses]
                k = max(range(len(poses)), key=lambda i: (scored[i]["score"], -i))
                loads = scored[k]
            else:
                scored = [score_reinforce(gt, output_dir / "reinforced.step", P) for P in poses]
                k = max(range(len(poses)), key=lambda i: (scored[i]["score"], -i))
            T = poses[k]
            report["pose"] = {"symmetric_poses": len(poses), "chosen": k,
                              "chosen_by": "loads" if loads is not None else "reinforce",
                              "scores": [s["score"] for s in scored]}
        report["reinforce"] = score_reinforce(gt, output_dir / "reinforced.step", T)
        report["load_inference"] = loads if loads is not None else score_loads(gt, output_dir / "loads.json", T)
        report["diagnosis"] = score_diagnosis(gt, output_dir / "diagnosis.json", T)
    except Exception:  # noqa: BLE001 - a verifier crash must still produce a report
        report["error"] = traceback.format_exc()
        report.setdefault("restore", {"score": 0.0})
        report.setdefault("reinforce", {"score": 0.0})
        report.setdefault("load_inference", {"score": 0.0})
    r, s = report["restore"]["score"], report["reinforce"]["score"]
    report["mendscore"] = round(r * s, 4)
    report["summary"] = {"mendscore": report["mendscore"], "restore": r, "reinforce": s,
                         "load_inference": report["load_inference"]["score"]}
    return report


def write_reports(report: dict, log_dir: Path) -> None:
    """score.json (full report) + Harbor-style reward.json / reward.txt."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "score.json").write_text(json.dumps(report, indent=2, default=_json_default))
    (log_dir / "reward.json").write_text(json.dumps(report["summary"]))
    (log_dir / "reward.txt").write_text(f"{report['mendscore']}\n")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and math.isinf(o):
        return "inf"
    raise TypeError(type(o))
