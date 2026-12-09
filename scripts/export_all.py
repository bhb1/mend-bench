"""Export viewer data for every part: meshes (weak, strong, agent reinforced), scans, loads, scores.

usage: export_all.py <out.json> <pid>=<trial_dir> ...    (trial_dir: a Harbor trial folder)
Notes per part are read from notes.json next to out.json if present.
"""
import json, sys, base64, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
from mendcad.geometry import load_step, tessellate, sample_surface, mass_g, single_solid, transform_shape
from mendcad.align import register, self_symmetries
from mendcad.parts import get_part
from mendcad.spec import Region

UP = {"phys_bracket": [0, 0, 1], "phys_hook": [0, 1, 0], "phys_flange": [0, 1, 0], "hinge_leaf": [0, 0, 1],
      "snap_hook": [0, 0, 1], "bellcrank": [0, 0, 1], "bar_clamp_arm": [0, 0, 1], "motor_mount": [0, 0, 1]}
LABEL = {"phys_bracket": "L shelf bracket", "phys_hook": "J wall hook", "phys_flange": "Flanged hub", "phys_arm": "Crank arm", "phys_coupling": "90° elbow",
         "clevis_bracket": "Clevis bracket", "motor_mount": "Motor mount", "pipe_saddle": "Pipe saddle",
         "bellcrank": "Bellcrank", "lifting_lug": "Lifting lug", "hinge_leaf": "Hinge leaf",
         "bar_clamp_arm": "Bar clamp arm", "shaft_coupler": "Shaft coupler", "snap_hook": "Snap hook",
         "tee_plate": "Tee plate"}


def enc(mesh):
    V = np.asarray(mesh.vertices, float); F = np.asarray(mesh.faces, np.uint32)
    lo = V.min(0); sc = float((V.max(0) - lo).max())
    return {"lo": lo.round(4).tolist(), "scale": sc, "nf": len(F),
            "v": base64.b64encode(np.round((V - lo) / sc * 65535).astype(np.uint16).tobytes()).decode(),
            "f": base64.b64encode(F.tobytes()).decode()}


def cluster_decimate(mesh, cell):
    """Vertex-clustering decimation (display only): snap vertices to a grid of `cell` mm, merge, and drop
    collapsed triangles."""
    import trimesh
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    key = np.floor((V - V.min(0)) / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    newV = np.zeros((inv.max() + 1, 3)); cnt = np.zeros(inv.max() + 1)
    np.add.at(newV, inv, V); np.add.at(cnt, inv, 1); newV /= cnt[:, None]
    nF = inv[F]
    keep = (nF[:, 0] != nF[:, 1]) & (nF[:, 1] != nF[:, 2]) & (nF[:, 0] != nF[:, 2])
    return trimesh.Trimesh(newV, nF[keep], process=True)


def broken_pieces(pid, weak, task_dir):
    """The exact pieces the task's scans were taken from (fracture is deterministic), pulled apart along
    the crack normal for display."""
    from mendcad.fracture import fracture
    ref = json.loads((task_dir / "tests/hidden/reference.json").read_text())["fracture"]
    o, n = np.asarray(ref["origin"], float), np.asarray(ref["normal"], float)
    fr = fracture(weak, o, n, seed=0)
    size = float(np.linalg.norm(np.ptp(np.vstack([f.vertices for f in fr.fragments]), axis=0)))
    out = []
    for f in fr.fragments:
        m = cluster_decimate(f, max(0.5, size / 120))
        side = np.sign((np.asarray(f.vertices).mean(0) - o) @ n) or 1.0
        m.apply_translation(n * side * size * 0.06)
        out.append(enc(m))
    return out


def centre(r, T=None):
    c = np.asarray((r if isinstance(r, Region) else Region.from_dict(r)).center_point(), float)
    return (T[:3, :3] @ c + T[:3, 3]).tolist() if T is not None else c.tolist()


def scans(task_dir):
    out, info = [], []
    for i, f in enumerate(sorted((task_dir / "environment/inputs/scan").glob("*.ply"))):
        lines = f.read_text().split("\n"); h = lines.index("end_header") + 1
        A = np.loadtxt(lines[h:]); X, N = A[:, :3], A[:, 3:6]
        b = X.max(0) - X.min(0); info.append({"file": f.name, "n": len(X), "size": b.round(1).tolist()})
        k = np.random.default_rng(5).choice(len(X), min(16000, len(X)), replace=False); X, N = X[k], N[k]
        lo = X.min(0); sc = float((X.max(0) - lo).max())
        out.append({"lo": lo.round(4).tolist(), "scale": sc, "n": len(X),
                    "v": base64.b64encode(np.round((X - lo) / sc * 65535).astype(np.uint16).tobytes()).decode(),
                    "nrm": base64.b64encode(np.round(N / np.linalg.norm(N, axis=1, keepdims=True) * 127).astype(np.int8).tobytes()).decode()})
    return out, info


def export(pid, trial):
    trial = Path(trial); ao = trial / "verifier/agent_output"
    sp = trial / "verifier/score_rescored.json"
    s = json.loads((sp if sp.exists() else trial / "verifier/score.json").read_text())
    task_dir = next(Path(".").glob(f"tasks*/{pid}-synthetic-s0-infer"))
    part = get_part(pid); weak, strong = part.weak(), part.strong()
    spec = part.task_spec(mass_g(strong, 1.24e-3)); lc = spec.load_cases[0]
    d = {"label": LABEL.get(pid, pid), "up": UP.get(pid, [0, 0, 1]),
         "mass": {"weak": round(mass_g(weak, 1.24e-3), 2), "strong": round(mass_g(strong, 1.24e-3), 2)},
         "meshes": {"weak": enc(tessellate(weak, 0.15)), "strong": enc(tessellate(strong, 0.15))},
         "fixed": [centre(r) for r in lc.fixed],
         "true_loads": [{"at": np.mean([centre(r) for r in lc.load], 0).tolist(), "f": list(lc.force)}]
                       + [{"at": np.mean([centre(r) for r in regs], 0).tolist(), "f": list(f)} for regs, f in lc.extra_loads],
         "crack": json.loads((task_dir / "tests/hidden/reference.json").read_text())["fracture"]["origin"]}
    d["scans"], d["scan_info"] = scans(task_dir)
    d["pieces"] = broken_pieces(pid, weak, task_dir)
    rs, li = s.get("reinforce", {}), s.get("load_inference", {})
    fea = rs.get("fea") or {}
    d["scores"] = {"restore": s.get("restore", {}).get("score", 0), "reinforce": rs.get("score", 0),
                   "loads": li.get("score", 0), "reason": rs.get("reason", ""),
                   "direction_deg": (li.get("direction") or {}).get("angle_deg"),
                   "sub": {k: (li.get(k) or {}).get("score") for k in ("supports", "contact", "load_location", "direction", "magnitude", "fracture_consistency")}}
    d["sf"] = {"weak": min((v["weak_safety_factor"] for v in fea.values()), default=None),
               "strong": min((v["strong_safety_factor"] for v in fea.values()), default=None),
               "fable": min((v["safety_factor"] for v in fea.values()), default=None)}
    d["mass"]["cap"] = (rs.get("constraints") or {}).get("mass_cap_g")
    d["mass"]["fable"] = (rs.get("constraints") or {}).get("mass_g")
    d["fable_loads"], d["fable_crack"] = [], None
    if (ao / "restored.step").exists():
        wp, wn = sample_surface(tessellate(weak), 8000, seed=1)
        rest = single_solid(load_step(ao / "restored.step"))
        T = register(sample_surface(tessellate(rest), 8000, seed=2)[0], wp, reference_normals=wn).T
        k = (s.get("pose") or {}).get("chosen", 0)
        if k:
            T = self_symmetries(wp, wn)[k - 1] @ T
        if (ao / "reinforced.step").exists():
            try:
                d["meshes"]["fable"] = enc(tessellate(transform_shape(single_solid(load_step(ao / "reinforced.step")), T), 0.15))
            except Exception as e:  # noqa: BLE001
                print(pid, "reinforced not exportable:", e)
        if (ao / "loads.json").exists():
            L = json.loads((ao / "loads.json").read_text())["load_cases"][0]
            R = T[:3, :3]
            d["fable_loads"] = [{"at": np.mean([centre(r, T) for r in L["load"]], 0).tolist(), "f": (R @ np.asarray(L["force"], float)).tolist()}]
            for e in L.get("extra_loads", []) or []:
                regs, f = (e["load"], e["force"]) if isinstance(e, dict) else e
                d["fable_loads"].append({"at": np.mean([centre(r, T) for r in regs], 0).tolist(), "f": (R @ np.asarray(f, float)).tolist()})
    print(pid, "exported", {k: v["nf"] for k, v in d["meshes"].items()}, flush=True)
    return d


if __name__ == "__main__":
    # usage: export_all.py <out_dir> <pid>=<trial_dir> ...  -> <out_dir>/data/<pid>.json and <out_dir>/index.json
    out = Path(sys.argv[1]); (out / "data").mkdir(parents=True, exist_ok=True)
    notes = json.loads((out / "notes.json").read_text()) if (out / "notes.json").exists() else {}
    for a in sys.argv[2:]:
        pid, trial = a.split("=", 1)
        d = export(pid, trial)
        (out / "data" / f"{pid}.json").write_text(json.dumps(d))
    index = {}
    for f in sorted((out / "data").glob("*.json")):
        d = json.loads(f.read_text())
        if f.stem in notes:
            d["note"] = notes[f.stem]; f.write_text(json.dumps(d))
        index[f.stem] = {"label": d["label"], "group": "printed" if f.stem.startswith("phys_") else "harder",
                         "scores": d["scores"]}
    (out / "index.json").write_text(json.dumps(index, indent=1)); print("index", len(index), "parts")
