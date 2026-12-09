"""Slide-ready results table (16:9 PNG), built from the same score files as the paper.

usage: .venv/bin/python paper/make_slide_table.py   -> paper/figures/slide_results_table.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Arial"
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from make_tables import HARDER, PRINTED, agent, baseline, mean  # noqa: E402

OUT = Path(__file__).parent / "figures" / "slide_results_table.png"


def agent_row(a):
    def m(pids, k):
        return mean([(agent(a, p) or {}).get(k) for p in pids])
    rows = [agent(a, p) for p in HARDER + PRINTED]
    rows = [r for r in rows if r]
    cost = sum(float(r.get("cost") or 0) for r in rows) / len(rows)
    return [m(HARDER + PRINTED, "restore"), m(HARDER, "reinforce"), m(PRINTED, "reinforce"),
            m(HARDER, "loads"), m(PRINTED, "loads"), cost]


def base_row(name):
    h = [baseline(p, name) for p in HARDER]
    pr = [baseline(p, name) for p in PRINTED]
    hv = mean([v["reinforce"] for v in h if v])
    pv = mean([v["reinforce"] for v in pr if v]) if any(pr) else None
    return [None, hv, pv, None, None, None]


rows = [("Fable 5.2", "Claude Code", agent_row("fable"), "#c8742a"),
        ("GPT-6.2 Astra", "Codex", agent_row("gpt62astra-codex"), "#2a6fb0")]

cols = ["Restore", "Reinforce\nharder set", "Reinforce\nprinted parts", "Load inference\nharder set",
        "Load inference\nprinted parts", "Cost\nper part"]
best = {}
for j in range(5):  # highlight the best agent score per column (agents only)
    vals = [r[2][j] for r in rows[:2] if r[2][j] is not None]
    best[j] = max(vals) if vals else None

INK, MUTE, RULE = "#121212", "#5b6670", "#d6dde2"
fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
ax.text(0.8, 8.15, "Mend-Bench results: 15 broken parts, one run per agent per part", fontsize=30, weight="bold", color=INK, va="center")
ax.text(0.8, 7.55, "Scores from 0 to 1. Each agent ran in its vendor's own harness. 10 harder parametric parts plus 5 printed designs.",
        fontsize=15, color=MUTE, va="center")

x0, xname, colx = 0.8, 0.8, [5.6, 7.35, 9.1, 10.85, 12.6, 14.35]
yh, dy = 6.05, 1.25
for x, c in zip(colx, cols):
    ax.text(x, yh, c, ha="center", va="center", fontsize=14, color=MUTE, weight="bold", linespacing=1.15)
ax.plot([x0, 15.2], [yh - 0.55, yh - 0.55], color=INK, lw=1.5)
# group bands behind the reinforce and loads columns
BOT = yh - 0.55 - 2 * dy - 0.35
for xa, xb in ((colx[1], colx[2]), (colx[3], colx[4])):
    ax.add_patch(Rectangle(((xa - 0.8), BOT), (xb - xa) + 1.6, yh - 0.55 - BOT, color="#f3f6f8", zorder=0))

for i, (name, sub, vals, col) in enumerate(rows):
    y = yh - 1.2 - i * dy
    ax.add_patch(FancyBboxPatch((x0, y - 0.13), 0.26, 0.26, boxstyle="round,pad=0,rounding_size=0.06", color=col))
    ax.text(xname + 0.45, y + 0.12, name, fontsize=19, weight="bold" if i < 2 else "normal", color=INK, va="center")
    ax.text(xname + 0.45, y - 0.24, sub, fontsize=13, color=MUTE, va="center")
    for j, (x, v) in enumerate(zip(colx, vals)):
        if v is None:
            ax.text(x, y, "–", ha="center", va="center", fontsize=19, color="#b3bcc3")
            continue
        if j == 5:
            ax.text(x, y, f"${v:.2f}", ha="center", va="center", fontsize=19, color=INK)
            continue
        is_best = i < 2 and best.get(j) is not None and abs(v - best[j]) < 1e-9 and \
            abs(rows[0][2][j] - rows[1][2][j]) > 0.005
        ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=21, color=INK, weight="bold" if is_best else "normal")
        ax.add_patch(Rectangle((x - 0.55, y - 0.36), 1.1 * max(0, min(1, v)), 0.07, color=col, alpha=0.85))

ax.plot([x0, 15.2], [BOT, BOT], color=INK, lw=1.2)
ax.text(0.8, BOT - 0.45, "Bold = better of the two agents. Oracle (ground truth) scores ≥ 0.98 on every part and stage.",
        fontsize=13.5, color=MUTE, va="center")
ax.text(0.8, BOT - 0.85, "Most reinforce losses are broken fit limits, which score 0: 3 of 10 harder parts for each agent.",
        fontsize=13.5, color=MUTE, va="center")
fig.savefig(OUT, dpi=120)
print("wrote", OUT)
