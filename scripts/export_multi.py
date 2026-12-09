"""Multi-agent dashboard data and STEP collection.

usage: export_multi.py <out_dir> <step_dir> parts <pid>=<task_dir> ...
       export_multi.py <out_dir> <step_dir> agent <agent_id> "<Agent label>" <pid>=<trial_dir> ...
       export_multi.py <out_dir> <step_dir> index

out_dir/data/parts/<pid>.json      original, pieces, scans, reference, true loads (shared)
out_dir/data/agents/<a>/<pid>.json agent's reinforced mesh, loads, scores, note
out_dir/index.json                 parts, agents, scores
step_dir/<agent>/<pid>/            the agent's STEP files as written, plus *_aligned.step in the part's frame
"""
import json, sys, shutil, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from export_all import enc, centre, scans, broken_pieces, UP, LABEL  # noqa: E402
from mendcad.geometry import load_step, tessellate, sample_surface, mass_g, single_solid, transform_shape, export_step
from mendcad.align import register, self_symmetries
from mendcad.parts import get_part

SUB = ("supports", "contact", "load_location", "direction", "magnitude", "fracture_consistency")


def part_data(pid, task_dir):
    task_dir = Path(task_dir)
    part = get_part(pid); weak, strong = part.weak(), part.strong()
    spec = part.task_spec(mass_g(strong, 1.24e-3)); lc = spec.load_cases[0]
    d = {"label": LABEL.get(pid, pid), "up": UP.get(pid, [0, 0, 1]),
         "group": "printed" if pid.startswith("phys_") else "harder",
         "mass": {"weak": round(mass_g(weak, 1.24e-3), 2), "strong": round(mass_g(strong, 1.24e-3), 2)},
         "meshes": {"weak": enc(tessellate(weak, 0.15)), "strong": enc(tessellate(strong, 0.15))},
         "fixed": [centre(r) for r in lc.fixed],
         "true_loads": [{"at": np.mean([centre(r) for r in lc.load], 0).tolist(), "f": list(lc.force)}]
                       + [{"at": np.mean([centre(r) for r in regs], 0).tolist(), "f": list(f)} for regs, f in lc.extra_loads],
         "crack": json.loads((task_dir / "tests/hidden/reference.json").read_text())["fracture"]["origin"]}
    d["scans"], d["scan_info"] = scans(task_dir)
    d["pieces"] = broken_pieces(pid, weak, task_dir)
    return d


# USD per token on OpenRouter (prompt, cache read, output), for runs where Harbor records no cost
PRICES = {"gpt": (8e-6, 4e-7, 4e-5), "gemini": (3e-6, 1.5e-7, 1.5e-5)}


def _cost(res, agent):
    a = res.get("agent_result") or {}
    if a.get("cost_usd"):
        return round(a["cost_usd"], 2)
    pr = next((v for k, v in PRICES.items() if agent.startswith(k)), None)
    if not pr or not a.get("n_input_tokens"):
        return 0.0
    cached = a.get("n_cache_tokens") or 0
    return round((a["n_input_tokens"] - cached) * pr[0] + cached * pr[1] + (a.get("n_output_tokens") or 0) * pr[2], 2)


def _auto_note(s):
    """Plain summary from the score report, for agents without a hand-written note."""
    li, r = s.get("load_inference", {}), s.get("reinforce", {})
    bits = []
    if r.get("reason", "ok") != "ok":
        bits.append(f"Reinforce failed a limit check: {r['reason'].replace('gate(s) failed: ', '')}.")
    fea = r.get("fea") or {}
    if fea:
        sf = min(v["safety_factor"] for v in fea.values()); sr = min(v["strong_safety_factor"] for v in fea.values())
        bits.append(f"Worst-case safety factor {sf:.2f} against {sr:.2f} for the reference, at "
                    f"{r['constraints']['mass_g']:.2f} of {r['constraints']['mass_cap_g']:.2f} g.")
    if li.get("provided"):
        d = (li.get("direction") or {}).get("angle_deg"); m = (li.get("magnitude") or {}).get("ratio_to_true")
        fc = li.get("fracture_consistency") or {}
        missed = [n for k, n in (("supports", "supports"), ("contact", "contact"), ("load_location", "load location"))
                  if (li.get(k) or {}).get("score", 1) < 0.5]
        txt = f"Loads: force {d:.0f}° off" if d is not None else "Loads:"
        if m is not None:
            txt += f", {m:.2f}× the true size"
        if fc.get("predicted_vs_actual_break_mm") is not None:
            txt += f"; its loads put the crack {fc['predicted_vs_actual_break_mm']:.1f} mm from the real one"
        bits.append(txt + (f". Missed: {', '.join(missed)}." if missed else "."))
    else:
        bits.append("No loads.json was saved.")
    return bits


def agent_data(pid, trial, step_dir, agent):
    trial = Path(trial); ao = trial / "verifier/agent_output"
    sp = trial / "verifier/score_rescored.json"
    sfile = sp if sp.exists() else trial / "verifier/score.json"
    s = json.loads(sfile.read_text()) if sfile.exists() else {}
    res = json.loads((trial / "result.json").read_text()) if (trial / "result.json").exists() else {}
    rs, li = s.get("reinforce", {}), s.get("load_inference", {})
    fea = rs.get("fea") or {}
    d = {"scores": {"restore": s.get("restore", {}).get("score", 0), "reinforce": rs.get("score", 0),
                    "loads": li.get("score", 0), "reason": rs.get("reason", "") or ("no score: " + str((res.get("exception_info") or {}).get("exception_type")) if not s else ""),
                    "sub": {k: (li.get(k) or {}).get("score") for k in SUB}},
         "sf": min((v["safety_factor"] for v in fea.values()), default=None),
         "sf_ref": min((v["strong_safety_factor"] for v in fea.values()), default=None),
         "mass": (rs.get("constraints") or {}).get("mass_g"), "cap": (rs.get("constraints") or {}).get("mass_cap_g"),
         "cost": _cost(res, agent),
         "diagnosis": (s.get("diagnosis") or {}).get("cause", ""), "loads": [], "auto": _auto_note(s) if s else ["The trial produced no score."]}
    out = Path(step_dir) / agent / pid; out.mkdir(parents=True, exist_ok=True)
    for f in ao.glob("*") if ao.exists() else []:
        if f.is_file():
            shutil.copy2(f, out / f.name)
    if (ao / "restored.step").exists():
        weak = get_part(pid).weak()
        wp, wn = sample_surface(tessellate(weak), 8000, seed=1)
        try:
            rest = single_solid(load_step(ao / "restored.step"))
            T = register(sample_surface(tessellate(rest), 8000, seed=2)[0], wp, reference_normals=wn).T
            k = (s.get("pose") or {}).get("chosen", 0)
            if k:
                T = self_symmetries(wp, wn)[k - 1] @ T
            export_step(transform_shape(rest, T), out / "restored_aligned.step")
            if (ao / "reinforced.step").exists():
                rein = transform_shape(single_solid(load_step(ao / "reinforced.step")), T)
                export_step(rein, out / "reinforced_aligned.step")
                d["mesh"] = enc(tessellate(rein, 0.15))
            if (ao / "loads.json").exists():
                L = json.loads((ao / "loads.json").read_text())["load_cases"][0]; R = T[:3, :3]
                d["loads"] = [{"at": np.mean([centre(r, T) for r in L["load"]], 0).tolist(), "f": (R @ np.asarray(L["force"], float)).tolist()}]
                for e in L.get("extra_loads", []) or []:
                    regs, f = (e["load"], e["force"]) if isinstance(e, dict) else e
                    d["loads"].append({"at": np.mean([centre(r, T) for r in regs], 0).tolist(), "f": (R @ np.asarray(f, float)).tolist()})
        except Exception as e:  # noqa: BLE001 - an unreadable agent file shouldn't stop the export
            d["auto"].append(f"Its STEP files could not be aligned for display ({type(e).__name__}).")
    return d


def build_index(out):
    out = Path(out); idx = {"parts": {}, "agents": {}}
    meta = json.loads((out / "agents.json").read_text()) if (out / "agents.json").exists() else {}
    for f in sorted((out / "data/parts").glob("*.json")):
        d = json.loads(f.read_text()); idx["parts"][f.stem] = {"label": d["label"], "group": d["group"]}
    for a in sorted((out / "data/agents").glob("*")):
        rows = {}
        for f in sorted(a.glob("*.json")):
            d = json.loads(f.read_text()); rows[f.stem] = {**d["scores"], "cost": d["cost"]}
        idx["agents"][a.name] = {"label": meta.get(a.name, a.name), "scores": rows}
    order = [k for k in meta if k in idx["agents"]] + [k for k in idx["agents"] if k not in meta]
    idx["agent_order"] = order
    (out / "index.json").write_text(json.dumps(idx, indent=1))
    print("index:", len(idx["parts"]), "parts,", {k: len(v["scores"]) for k, v in idx["agents"].items()})


if __name__ == "__main__":
    out, step_dir, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    (out / "data/parts").mkdir(parents=True, exist_ok=True)
    if mode == "parts":
        for a in sys.argv[4:]:
            pid, td = a.split("=", 1)
            (out / "data/parts" / f"{pid}.json").write_text(json.dumps(part_data(pid, td))); print(pid, "part data", flush=True)
    elif mode == "agent":
        agent, label = sys.argv[4], sys.argv[5]
        meta = json.loads((out / "agents.json").read_text()) if (out / "agents.json").exists() else {}
        meta[agent] = label; (out / "agents.json").write_text(json.dumps(meta, indent=1))
        notes = json.loads((out / f"notes_{agent}.json").read_text()) if (out / f"notes_{agent}.json").exists() else {}
        (out / "data/agents" / agent).mkdir(parents=True, exist_ok=True)
        for a in sys.argv[6:]:
            pid, trial = a.split("=", 1)
            d = agent_data(pid, trial, step_dir, agent)
            if pid in notes:
                d["note"] = notes[pid]
            (out / "data/agents" / agent / f"{pid}.json").write_text(json.dumps(d)); print(agent, pid, "done", flush=True)
    build_index(out)
