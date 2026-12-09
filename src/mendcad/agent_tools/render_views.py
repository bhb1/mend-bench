"""Render 4 views (iso, front, side, top) of a STEP/STL/PLY file to a PNG.

usage: python render_views.py <file.step|.stl|.ply|.obj> <out.png>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def load(path: Path):
    if path.suffix.lower() in {".step", ".stp"}:
        import cadquery as cq
        shape = cq.importers.importStep(str(path)).val()
        v, f = shape.tessellate(0.1, 0.3)
        return trimesh.Trimesh(np.array([[p.x, p.y, p.z] for p in v]), np.array(f))
    obj = trimesh.load(str(path))
    return obj


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    obj = load(src)
    views = [("iso", 25, -60), ("front (-Y)", 0, -90), ("side (+X)", 0, 0), ("top (+Z)", 90, -90)]
    fig = plt.figure(figsize=(12, 10))
    if isinstance(obj, trimesh.Trimesh):
        pts = obj.vertices
    else:
        pts = np.asarray(obj.vertices)
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    for k, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        if isinstance(obj, trimesh.Trimesh) and len(obj.faces):
            light = np.clip(obj.face_normals @ np.array([0.3, -0.5, 0.8]), 0.15, 1)
            col = np.c_[light * 0.55, light * 0.65, light * 0.85, np.ones_like(light)]
            ax.add_collection3d(Poly3DCollection(obj.triangles, facecolors=col, edgecolor="none"))
        else:
            sel = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 15000), replace=False)]
            ax.scatter(*sel.T, s=0.3, c=sel[:, 2], cmap="viridis")
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.view_init(elev, azim); ax.set_title(name)
    fig.suptitle(f"{src.name}  bbox {np.round(lo, 2).tolist()} .. {np.round(hi, 2).tolist()} mm")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
