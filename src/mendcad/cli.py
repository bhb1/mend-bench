"""Mend-Bench command line.

  mendcad list-parts
  mendcad build-task --part l_bracket [--variant synthetic|physical] [--scan-dir DIR] [--seed 0]
                     [--no-fea-tool] [--oracle-restore]
                     [--load-info infer|described|coordinates] [--out tasks]
  mendcad verify --hidden TASK/tests/hidden --output OUTPUT_DIR --logs LOG_DIR
  mendcad baseline --task TASK --name oracle|no_reinforce|naive_thicken --out runs/NAME [--verify]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="mendcad")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-parts")
    cp = sub.add_parser("check-part", help="validate a part definition and run its FEA")
    cp.add_argument("part")
    ds = sub.add_parser("describe-step", help="list a STEP file's holes and flat faces with IDs")
    ds.add_argument("files", nargs="+")

    b = sub.add_parser("build-task")
    b.add_argument("--part", required=True)
    b.add_argument("--variant", default="synthetic", choices=["synthetic", "physical"])
    b.add_argument("--scan-dir", type=Path)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--no-fea-tool", action="store_true")
    b.add_argument("--oracle-restore", action="store_true")
    b.add_argument("--load-info", default="infer", choices=["infer", "described", "coordinates"],
                   help="infer: agent gets no load info and must output loads.json (default)")
    b.add_argument("--out", type=Path, default=Path("tasks"))

    v = sub.add_parser("verify")
    v.add_argument("--hidden", type=Path, required=True)
    v.add_argument("--output", type=Path, required=True)
    v.add_argument("--logs", type=Path, required=True)

    bl = sub.add_parser("baseline")
    bl.add_argument("--task", type=Path, required=True)
    bl.add_argument("--name", required=True)
    bl.add_argument("--out", type=Path, required=True)
    bl.add_argument("--verify", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "list-parts":
        from .parts import all_part_ids
        print("\n".join(all_part_ids()))
    elif a.cmd == "check-part":
        from .check_part import check_part
        check_part(a.part)
    elif a.cmd == "describe-step":
        from .describe import print_description
        for f in a.files:
            print_description(Path(f))
            print()
    elif a.cmd == "build-task":
        from .task_builder import build_task
        build_task(a.part, a.out, a.variant, a.scan_dir, a.seed, not a.no_fea_tool, a.oracle_restore, a.load_info)
    elif a.cmd == "verify":
        from .verifier import verify, write_reports
        report = verify(a.hidden, a.output)
        write_reports(report, a.logs)
        print(json.dumps(report["summary"]))
    elif a.cmd == "baseline":
        from .baselines import run_baseline
        hidden = a.task / "tests" / "hidden"
        run_baseline(a.name, hidden, a.out / "output")
        if a.verify:
            from .verifier import verify, write_reports
            report = verify(hidden, a.out / "output")
            write_reports(report, a.out / "logs")
            print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
