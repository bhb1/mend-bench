"""Run linear-elastic FEA on a STEP file with load cases you define.

usage: python run_fea.py <part.step> <loads.json> [--material material.json] [--mesh-size 1.6]

loads.json: {"load_cases": [{"name", "fixed": [regions], "load": [regions], "force": [fx,fy,fz],
             "rollers": [[region, axis_index], ...]}]}
Regions ("cylinder": center/axis/radius/half_length, "sphere": center/radius, "box": lo/hi) are in
the same frame as part.step. The output reports how many boundary faces each region matched, so you
can tell when a region missed the part (0 faces).

Outputs per load case: safety_factor (strength / hot_spot_stress, von Mises), hot_spot_location,
crack_origin (where the highest tensile stress is: where a brittle part would start to crack),
crack_normal (the tensile direction there, i.e. the normal of the crack plane), max_tension (MPa).
"""

import argparse
import json
from pathlib import Path

from mendcad.fea import run_fea_cases
from mendcad.geometry import check_validity, load_step, single_solid
from mendcad.spec import Material, load_cases_from_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("load_json")
    ap.add_argument("--material", default="/app/inputs/material.json")
    ap.add_argument("--mesh-size", type=float, default=1.6)
    ap.add_argument("--exclusion", type=float, default=2.5)
    a = ap.parse_args()

    shape = load_step(Path(a.step))
    v = check_validity(shape)
    if not v.ok:
        print(json.dumps({"error": f"invalid solid: {v.reason}"}))
        return
    mat = Material(**json.loads(Path(a.material).read_text())) if Path(a.material).exists() else Material()
    d = json.loads(Path(a.load_json).read_text())
    out = {}
    cases = load_cases_from_dict(d)
    # One mesh + one factorization per support set: extra load cases with the same supports are cheap.
    for case, r in zip(cases, run_fea_cases(single_solid(shape), cases, mat, a.mesh_size, a.exclusion)):
        out[case.name] = {k: r.to_dict()[k] for k in ("safety_factor", "hot_spot_stress", "peak_stress", "max_displacement",
                                                       "hot_spot_location", "crack_origin", "crack_normal", "max_tension",
                                                       "n_fixed_facets", "n_load_facets", "ok", "error")}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
