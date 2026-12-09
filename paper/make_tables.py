"""Build the paper's results tables and figure from the score files (so no number is typed by hand).

usage: .venv/bin/python paper/make_tables.py
reads  docs/dashboard/index.json (agent runs, via scripts that export each trial's score.json) and
       runs_gen10/, runs_physical/ (oracle and baseline runs)
writes paper/tables/*.tex, paper/figures/loads_by_part.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
IDX = json.loads((ROOT / "docs/dashboard/index.json").read_text())
AG = {"fable": "Fable 5.2 (Claude Code)", "gpt62astra-codex": "GPT-6.2 Astra (Codex)"}
HARDER = ["clevis_bracket", "motor_mount", "pipe_saddle", "bellcrank", "lifting_lug", "hinge_leaf", "bar_clamp_arm",
          "shaft_coupler", "snap_hook", "tee_plate"]
PRINTED = ["phys_bracket", "phys_hook", "phys_flange", "phys_arm", "phys_coupling"]
NAME = {p: IDX["parts"][p]["label"] for p in IDX["parts"]}


def baseline(pid, name):
    for base in ("runs_gen10", "runs_physical"):
        for sub in ("logs2", "logs"):
            f = ROOT / base / f"{pid}-{name}" / sub / "score.json"
            if f.exists():
                return json.loads(f.read_text())["summary"]
    return None


def agent(a, pid):
    return IDX["agents"].get(a, {}).get("scores", {}).get(pid)


def f2(x):
    return "--" if x is None else f"{float(x):.2f}"


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main_table():
    lines = [r"\begin{tabular}{l ccc ccc c c}", r"\toprule",
             r" & \multicolumn{3}{c}{Fable 5.2 (Claude Code)} & \multicolumn{3}{c}{GPT-6.2 Astra (Codex)} & \multicolumn{2}{c}{Reinforce baselines} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
             r"Part & Rest. & Reinf. & Loads & Rest. & Reinf. & Loads & None & Thicken \\", r"\midrule"]
    agg = {a: {k: [] for k in ("restore", "reinforce", "loads")} for a in AG}
    for group, pids in (("Harder set", HARDER), ("Printed designs", PRINTED)):
        lines.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{group}}}}} \\")
        for p in pids:
            cells = []
            for a in AG:
                s = agent(a, p)
                for k in ("restore", "reinforce", "loads"):
                    v = None if s is None else s[k]
                    cells.append(f2(v))
                    if v is not None:
                        agg[a][k].append(v)
            nr, nt = baseline(p, "no_reinforce"), baseline(p, "naive_thicken")
            cells += [f2(nr and nr["reinforce"]), f2(nt and nt["reinforce"])]
            lines.append(f"{NAME[p]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"Mean (all) & " + " & ".join(f2(mean(agg[a][k])) for a in AG for k in ("restore", "reinforce", "loads")) + r" & & \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables/main_results.tex").write_text("\n".join(lines) + "\n")


def summary_table():
    rows = [r"\begin{tabular}{l l c ccc c}", r"\toprule",
            r"Agent & Harness & Parts & Restore & Reinforce & Loads & Cost (USD) \\", r"\midrule"]
    spec = [("fable", "Fable 5.2", "Claude Code"), ("gpt62astra-codex", "GPT-6.2 Astra", "Codex"),
            ("gpt62astra", "GPT-6.2 Astra", "Claude Code"), ("gemini4neon", "Gemini 4 Neon", "Claude Code")]
    for a, model, harness in spec:
        sc = IDX["agents"].get(a, {}).get("scores", {})
        if not sc:
            continue
        vals = list(sc.values())
        cost = sum(float(v.get("cost") or 0) for v in vals)
        est = "" if a in ("fable", "gpt62astra-codex") else r"$\approx$"
        rows.append(f"{model} & {harness} & {len(vals)} & " + " & ".join(f2(mean([v[k] for v in vals])) for k in ("restore", "reinforce", "loads"))
                    + f" & {est}{cost:.0f}" + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables/summary.tex").write_text("\n".join(rows) + "\n")


def oracle_line():
    vals = [baseline(p, "oracle") for p in HARDER + PRINTED]
    vals = [v for v in vals if v]
    lo = min(min(v["restore"], v["reinforce"], v["load_inference"]) for v in vals)
    (OUT / "tables/oracle_min.tex").write_text(f"{lo:.3f}")


def figure():
    pids = HARDER + PRINTED
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    w = 0.38
    for i, (a, col) in enumerate((("fable", "#c8742a"), ("gpt62astra-codex", "#2a6fb0"))):
        ys = [(agent(a, p) or {}).get("loads") for p in pids]
        ax.bar([j + (i - 0.5) * w for j in range(len(pids))], [y or 0 for y in ys], w, color=col, label=AG[a])
    ax.axvline(len(HARDER) - 0.5, color="0.6", lw=0.8, ls="--")
    ax.set_xticks(range(len(pids))); ax.set_xticklabels([NAME[p] for p in pids], rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Load-inference score", fontsize=8); ax.set_ylim(0, 1.05); ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.01), borderaxespad=0.0); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "figures/loads_by_part.pdf")


def macros():
    """\newcommand macros for numbers quoted in the text."""
    out = []
    for a, tag in (("fable", "Fable"), ("gpt62astra-codex", "Gpt")):
        for g, pids in (("Harder", HARDER), ("Printed", PRINTED), ("All", HARDER + PRINTED)):
            rows = [agent(a, p) for p in pids]
            rows = [r for r in rows if r]
            for k, K in (("restore", "Rest"), ("reinforce", "Reinf"), ("loads", "Loads")):
                out.append(f"\\newcommand{{\\{tag}{g}{K}}}{{{f2(mean([r[k] for r in rows]))}}}")
            out.append(f"\\newcommand{{\\{tag}{g}N}}{{{len(rows)}}}")
            out.append(f"\\newcommand{{\\{tag}{g}Cost}}{{{sum(float(r.get('cost') or 0) for r in rows):.0f}}}")
            out.append(f"\\newcommand{{\\{tag}{g}Gate}}{{{sum(1 for r in rows if float(r['reinforce']) == 0)}}}")
    for a, tag in (("fable", "Fable"), ("gpt62astra-codex", "Gpt")):   # crack explained vs direction right
        sub = [(agent(a, p) or {}).get("sub") or {} for p in HARDER + PRINTED if agent(a, p)]
        crack = [s for s in sub if (s.get("fracture_consistency") or 0) >= 0.9]
        both = [s for s in crack if (s.get("direction") or 0) >= 0.9]
        out.append(f"\\newcommand{{\\{tag}CrackN}}{{{len(crack)}}}")
        out.append(f"\\newcommand{{\\{tag}CrackDirN}}{{{len(both)}}}")
        out.append(f"\\newcommand{{\\{tag}RunN}}{{{len(sub)}}}")
    nr = [baseline(p, "no_reinforce") for p in HARDER]; nt = [baseline(p, "naive_thicken") for p in HARDER]
    out.append(f"\\newcommand{{\\NoneHarder}}{{{f2(mean([v['reinforce'] for v in nr if v]))}}}")
    out.append(f"\\newcommand{{\\ThickHarder}}{{{f2(mean([v['reinforce'] for v in nt if v]))}}}")
    (OUT / "tables/macros.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    (OUT / "tables").mkdir(exist_ok=True)
    main_table(); summary_table(); oracle_line(); macros(); figure()
    print("tables and figure written")
