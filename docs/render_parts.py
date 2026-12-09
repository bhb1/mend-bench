"""Render each part's weak and strong versions and the synthetic scan fragments its task ships.

usage: .venv/bin/python docs/render_parts.py <part_id> [<part_id> ...]   -> docs/<part_id>.png
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from mendcad.geometry import mass_g, tessellate
from mendcad.parts import get_part

ROOT = Path(__file__).resolve().parents[1]
LIGHT = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])


def draw_mesh(ax, V, F, color, lim):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.45 + 0.55 * np.abs(n @ LIGHT)
    base = np.array(matplotlib.colors.to_rgb(color))
    ax.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(base[None] * shade[:, None], 0, 1), edgecolor="none"))
    _frame(ax, lim)


def _frame(ax, lim):
    c, r = lim
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()


def render(pid: str):
    part = get_part(pid)
    weak, strong = part.weak(), part.strong()
    meshes = [tessellate(weak, 0.1), tessellate(strong, 0.1)]
    allv = np.vstack([m.vertices for m in meshes])
    lim = ((allv.min(0) + allv.max(0)) / 2, (allv.max(0) - allv.min(0)).max() / 2 * 0.95)
    scans = sorted(ROOT.glob(f"tasks*/{pid}-synthetic-s0-infer/environment/inputs/scan/*.ply"))
    views = [(25, -60), (25, 120)]
    ncol = 2 + len(scans)
    fig = plt.figure(figsize=(4.2 * ncol, 8))
    titles = [f"weak (breaks)\n{mass_g(weak, 1.24e-3):.1f} g", f"strong (reference)\n{mass_g(strong, 1.24e-3):.1f} g"]
    for j, (m, col, title) in enumerate(zip(meshes, ["#c9c9c9", "#9db8d9"], titles)):
        for i, (el, az) in enumerate(views):
            ax = fig.add_subplot(2, ncol, 1 + j + ncol * i, projection="3d")
            draw_mesh(ax, np.asarray(m.vertices), np.asarray(m.faces), col, lim)
            ax.view_init(el, az)
            if i == 0:
                ax.set_title(title, fontsize=11)
    for k, f in enumerate(scans):
        pts = np.asarray(trimesh.load(f).vertices)
        c = (pts.min(0) + pts.max(0)) / 2
        r = (pts.max(0) - pts.min(0)).max() / 2 * 0.95
        for i, (el, az) in enumerate(views):
            ax = fig.add_subplot(2, ncol, 3 + k + ncol * i, projection="3d")
            sub = pts[:: max(1, len(pts) // 6000)]
            ax.scatter(*sub.T, s=0.6, c=sub[:, 2], cmap="copper")
            _frame(ax, (c, r)); ax.view_init(el, az)
            if i == 0:
                ax.set_title(f"scan fragment {k} (as given)\n{len(pts)} points", fontsize=11)
    fig.suptitle(pid, fontsize=13)
    plt.tight_layout()
    out = ROOT / "docs" / f"{pid}.png"
    fig.savefig(out, dpi=100)
    print("wrote", out)


if __name__ == "__main__":
    for pid in sys.argv[1:]:
        render(pid)
