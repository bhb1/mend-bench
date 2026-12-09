"""Non-LLM baselines. Each writes restored.step / reinforced.step into an output dir.

oracle         ground-truth weak part + reference strong part + true loads (should score ~1.0)
no_reinforce   ground-truth weak part for both outputs (reinforce score = how weak the original is)
naive_thicken  ground-truth weak part + every thickness scaled up by the largest factor that still
               satisfies envelope, keep-out and mass limits. An agent that cannot beat this is not
               doing engineering.

All three use the ground-truth restoration (oracle restore), so they isolate the reinforce stage.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .geometry import export_step
from .parts import get_part
from .verifier import GroundTruth, _check_constraints

BASELINES = ("oracle", "no_reinforce", "naive_thicken")


def run_baseline(name: str, hidden_dir: Path, out_dir: Path, log=print) -> Path:
    gt = GroundTruth(hidden_dir)
    part = get_part(gt.spec.part_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weak = part.weak()
    export_step(weak, out_dir / "restored.step")
    if name == "oracle":
        reinforced = part.strong()
        lcs = [asdict(lc) for lc in gt.spec.visible_load_cases()]
        (out_dir / "loads.json").write_text(json.dumps({"load_cases": lcs}, indent=2))
    elif name == "no_reinforce":
        reinforced = weak
    elif name == "naive_thicken":
        if not part.thickness_params:
            raise ValueError(f"naive_thicken needs a parametric part; {part.part_id} has no thickness parameters")
        reinforced, best_k = weak, 1.0
        for k in np.arange(3.0, 1.0, -0.05):
            try:
                cand = part.build(**part.naive_params(float(k))).val()
            except Exception:  # noqa: BLE001 - some scales produce invalid geometry
                continue
            c = _check_constraints(gt, cand)
            if c["envelope_ok"] and c["keepouts_ok"] and c["mass_ok"]:
                reinforced, best_k = cand, float(k)
                break
        log(f"naive_thicken: thickness scale {best_k:.2f}")
    else:
        raise ValueError(f"unknown baseline {name}; choose from {BASELINES}")
    export_step(reinforced, out_dir / "reinforced.step")
    return out_dir
