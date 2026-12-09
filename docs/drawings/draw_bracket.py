"""Technical drawing set for Parts/PART1_Bracket_STRONG.step (A3, third-angle projection).

usage: .venv/bin/python docs/drawings/draw_bracket.py
writes docs/drawings/PART1_Bracket_STRONG_drawings.pdf and a PNG per sheet.

Every dimension is read from the STEP geometry (see `measure()`), not typed in.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import cadquery as cq
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Arc, Circle, Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from hlr import project  # noqa: E402

from mendcad.geometry import load_step, mass_g, single_solid  # noqa: E402
from mendcad.interfaces import cylinder_params  # noqa: E402

STEP = ROOT / "Parts" / "PART1_Bracket_STRONG.step"
W, H = 420.0, 297.0                      # A3 landscape, mm
THICK, THIN = 1.15, 0.5                  # line widths in points (0.4 mm / 0.18 mm)
FS, FS_S = 9.5, 7.5                      # text sizes in points (~3.5 mm / ~2.5 mm)
INK = "#111111"


# ----------------------------------------------------------------------------------------- geometry
def measure(s):
    bb = s.BoundingBox()
    m = {"x": (bb.xmin, bb.xmax), "y": (bb.ymin, bb.ymax), "z": (bb.zmin, bb.zmax)}
    holes, fillets = [], []
    for f in s.Faces():
        p = cylinder_params(f)
        if p is None:
            continue
        loc, d, r = p
        d = np.round(d / np.linalg.norm(d), 4)
        fb = f.BoundingBox()
        if r < 4:  # through holes
            c = np.array([(fb.xmin + fb.xmax) / 2, (fb.ymin + fb.ymax) / 2, (fb.zmin + fb.zmax) / 2])
            holes.append({"c": c, "r": r, "axis": np.abs(d)})
        else:
            fillets.append(r)
    planes = [f for f in s.Faces() if f.geomType() == "PLANE"]
    # leg thickness: the inner faces of the two legs (x = t on the vertical leg, z = -t under the top leg)
    t_v = min(f.Center().x for f in planes if f.normalAt().x > 0.99 and f.Center().x > 1)
    t_h = -max(f.Center().z for f in planes if f.normalAt().z < -0.99 and f.Center().z < -1)
    rib_y = sorted({round(f.Center().y, 3) for f in planes if abs(f.normalAt().y) > 0.99 and 1 < f.Center().y < 49})
    slope = [f for f in planes if abs(f.normalAt().x - 0.7071) < 1e-3 and abs(f.normalAt().z + 0.7071) < 1e-3 and f.Area() > 50][0]
    c = slope.Center()
    k = c.x - c.z                      # sloped face: x - z = k
    cham = [f for f in planes if abs(abs(f.normalAt().x) - 0.7071) < 1e-3 and abs(abs(f.normalAt().z) - 0.7071) < 1e-3 and f.Area() < 50]
    cham_w = 2 * min(abs(f.Center().x) for f in cham if abs(f.Center().z) < 1)  # 45° chamfer at the outer corner
    m.update(holes=holes, fillet_r=max(set(fillets), key=fillets.count), t_v=t_v, t_h=t_h, rib_y=rib_y,
             rib_k=k, chamfer=round(cham_w, 2), mass=mass_g(s, 1.24e-3), vol=s.Volume())
    return m


def section_faces(s, y):
    """Faces of the cut at Y = y (material on the +Y side kept), as polygons in (x, z)."""
    half = s.cut(cq.Solid.makeBox(200, 200, 200, pnt=cq.Vector(-100, y - 200, -100)))
    polys = []
    for f in half.Faces():
        if f.geomType() == "PLANE" and abs(f.normalAt().y) > 0.99 and abs(f.Center().y - y) < 1e-6:
            pts = []
            for e in f.outerWire().Edges():
                n = max(2, int(e.Length() / 0.3))
                pts += [e.positionAt(t) for t in np.linspace(0, 1, n)]
            polys.append(np.array([[p.x, p.z] for p in pts]))
    return half, polys


# ----------------------------------------------------------------------------------------- drawing kit
class Sheet:
    def __init__(self, pdf, title, number, total, scale_text, m):
        self.fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W); self.ax.set_ylim(0, H); self.ax.set_aspect("equal"); self.ax.axis("off")
        self.pdf, self.title, self.number, self.total, self.scale_text, self.m = pdf, title, number, total, scale_text, m
        self._frame()

    # -- frame and title block
    def _frame(self):
        a = self.ax
        a.add_patch(Rectangle((10, 10), W - 20, H - 20, fill=False, lw=1.6, ec=INK))
        for i in range(8):           # zone marks
            x = 10 + (W - 20) * (i + 0.5) / 8
            a.text(x, 6.5, str(i + 1), ha="center", va="center", fontsize=FS_S, color=INK)
            a.text(x, H - 6.5, str(i + 1), ha="center", va="center", fontsize=FS_S, color=INK)
        for i, ch in enumerate("ABCDEF"):
            y = H - 10 - (H - 20) * (i + 0.5) / 6
            a.text(6.5, y, ch, ha="center", va="center", fontsize=FS_S, color=INK)
            a.text(W - 6.5, y, ch, ha="center", va="center", fontsize=FS_S, color=INK)
        # title block, bottom right
        x0, y0, w, h = W - 10 - 170, 10, 170, 50
        a.add_patch(Rectangle((x0, y0), w, h, fill=False, lw=1.2, ec=INK))
        rh = 9.5
        rows = [y0 + 3 * rh, y0 + 2 * rh, y0 + rh, y0]
        for y in [y0 + 4 * rh] + rows[:-1]:
            a.plot([x0, x0 + w], [y, y], color=INK, lw=THIN)
        for x in (x0 + 60, x0 + 115):
            a.plot([x, x], [y0, y0 + 4 * rh], color=INK, lw=THIN)
        lab = lambda x, y, t: a.text(x + 1.5, y + rh - 1.0, t, fontsize=5.5, color="#555", va="top")  # noqa: E731
        val = lambda x, y, t, fs=FS: a.text(x + 1.5, y + 1.4, t, fontsize=fs, color=INK, va="bottom")  # noqa: E731
        a.text(x0 + 1.5, y0 + h - 1.0, "TITLE", fontsize=5.5, color="#555", va="top")
        a.text(x0 + 1.5, y0 + 4 * rh + 1.8, f"SHELF BRACKET, STRONG — {self.title}", fontsize=10.5, color=INK, va="bottom", weight="bold")
        m = self.m
        cells = [((x0, rows[0]), "PART", "PART1_Bracket_STRONG"), ((x0 + 60, rows[0]), "MATERIAL", "PLA (FDM print)"),
                 ((x0 + 115, rows[0]), "MASS", f"{m['mass']:.1f} g (solid)"),
                 ((x0, rows[1]), "SOURCE", "PART1_Bracket_STRONG.step"), ((x0 + 60, rows[1]), "UNITS", "mm"),
                 ((x0 + 115, rows[1]), "SCALE", self.scale_text),
                 ((x0, rows[2]), "DATE", date(2026, 12, 8).isoformat()), ((x0 + 60, rows[2]), "PROJECTION", "Third angle"),
                 ((x0 + 115, rows[2]), "SHEET", f"{self.number} of {self.total}"),
                 ((x0, y0), "GENERAL TOLERANCE", "ISO 2768-m unless stated"), ((x0 + 60, y0), "EDGES", f"Break {m['chamfer']:g}×45°"),
                 ((x0 + 115, y0), "DRAWING NO.", f"MC-BRK-001-{self.number}")]
        for (x, y), l, v in cells:
            lab(x, y, l); val(x, y, v, FS_S + 0.5)
        self._third_angle(x0 + 92, rows[2] + rh / 2)

    def _third_angle(self, x, y):
        a = self.ax
        a.add_patch(Polygon([[x, y - 1.8], [x + 5, y - 3], [x + 5, y + 3], [x, y + 1.8]], closed=True, fill=False, lw=0.6, ec=INK))
        a.add_patch(Circle((x + 10.5, y), 3, fill=False, lw=0.6, ec=INK)); a.add_patch(Circle((x + 10.5, y), 1.8, fill=False, lw=0.6, ec=INK))

    # -- views
    def view(self, shape, view_dir, x_dir, origin, scale, label=None, hidden=True, smooth=True, clip=None, label_gap=22):
        pr = project(shape, view_dir, x_dir)
        ox, oy = origin
        T = lambda p: np.column_stack([ox + scale * p[:, 0], oy + scale * p[:, 1]])  # noqa: E731

        def draw(polys, **kw):
            for p in polys:
                q = T(p)
                if clip is not None:   # densify so long straight edges survive clipping
                    seg = [np.linspace(q[i], q[i + 1], max(2, int(np.linalg.norm(q[i + 1] - q[i]) / 0.2)))[:-1] for i in range(len(q) - 1)]
                    q = np.vstack(seg + [q[-1:]])
                    (cx0, cy0), (cx1, cy1) = clip
                    inside = (q[:, 0] >= cx0) & (q[:, 0] <= cx1) & (q[:, 1] >= cy0) & (q[:, 1] <= cy1)
                    if not inside.any():
                        continue
                    q = np.where(inside[:, None], q, np.nan)
                self.ax.plot(q[:, 0], q[:, 1], solid_capstyle="round", **kw)
        if hidden:
            draw(pr["hidden"], color=INK, lw=THIN, ls=(0, (3, 1.5)))
        if smooth:
            draw(pr["smooth"], color=INK, lw=THIN * 0.8)
        draw(pr["visible"], color=INK, lw=THICK)
        if label:
            xs = [T(p)[:, 0] for p in pr["visible"]]; ys = [T(p)[:, 1] for p in pr["visible"]]
            lo = min(min(v) for v in ys); cx = (min(min(v) for v in xs) + max(max(v) for v in xs)) / 2
            self.ax.text(cx, lo - label_gap, label,
                         ha="center", va="top", fontsize=FS, color=INK, weight="bold")
        return T

    # -- dimensioning (all coordinates on the sheet, mm)
    def _arrows(self, p, q):
        self.ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<|-|>", lw=THIN, color=INK, shrinkA=0, shrinkB=0, mutation_scale=7))

    def dim_h(self, x1, y1, x2, y2, yd, text, above=True):
        """Horizontal dimension between (x1, y1) and (x2, y2), dimension line at yd."""
        for x, y in ((x1, y1), (x2, y2)):
            s = 1 if yd > y else -1
            self.ax.plot([x, x], [y + s * 1.0, yd + s * 2.0], color=INK, lw=THIN)
        self._arrows((x1, yd), (x2, yd))
        self.ax.text((x1 + x2) / 2, yd + (0.8 if above else -0.8), text, ha="center", va="bottom" if above else "top", fontsize=FS, color=INK)

    def dim_v(self, x1, y1, x2, y2, xd, text, left=True):
        for x, y in ((x1, y1), (x2, y2)):
            s = 1 if xd > x else -1
            self.ax.plot([x + s * 1.0, xd + s * 2.0], [y, y], color=INK, lw=THIN)
        self._arrows((xd, y1), (xd, y2))
        self.ax.text(xd + (-0.8 if left else 0.8), (y1 + y2) / 2, text, ha="right" if left else "left", va="center",
                     fontsize=FS, color=INK, rotation=90 if False else 0)

    def leader(self, pt, tx, ty, text, ha="left"):
        self.ax.annotate(text, xy=pt, xytext=(tx, ty), fontsize=FS, color=INK, ha=ha, va="center",
                         arrowprops=dict(arrowstyle="-|>", lw=THIN, color=INK, shrinkA=1, shrinkB=0, mutation_scale=7,
                                         connectionstyle="arc3"))

    def center_mark(self, x, y, r):
        e = r + 2.0
        self.ax.plot([x - e, x + e], [y, y], color=INK, lw=THIN * 0.8, ls=(0, (8, 1.5, 1.5, 1.5)))
        self.ax.plot([x, x], [y - e, y + e], color=INK, lw=THIN * 0.8, ls=(0, (8, 1.5, 1.5, 1.5)))

    def centerline(self, p, q):
        self.ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=THIN * 0.8, ls=(0, (10, 2, 2, 2)))

    def note(self, x, y, lines, fs=FS_S + 0.5, head=None):
        if head:
            self.ax.text(x, y, head, fontsize=FS, color=INK, weight="bold", va="top"); y -= 6
        for i, l in enumerate(lines):
            self.ax.text(x, y - i * 4.6, l, fontsize=fs, color=INK, va="top")

    def save(self, png):
        self.pdf.savefig(self.fig)
        self.fig.savefig(png, dpi=110)
        plt.close(self.fig)


# ----------------------------------------------------------------------------------------- sheets
FRONT = ((0, -1, 0), (1, 0, 0))     # from -Y: x right, z up
TOP = ((0, 0, 1), (1, 0, 0))        # from +Z: x right, y up
RIGHT = ((1, 0, 0), (0, 1, 0))      # from +X: y right, z up
BACK = ((-1, 0, 0), (0, -1, 0))     # from -X (the wall side): -y right, z up
ISO = ((1, -1, 1), (1, 1, 0))


def sheet1(pdf, s, m):
    sh = Sheet(pdf, "GENERAL ARRANGEMENT", 1, 3, "1.8:1 (iso 1.25:1)", m)
    S = 1.8
    X0, Z0 = 50.0, 155.0             # sheet position of model x=0, z=0 in the front view
    Y0 = 183.0                       # sheet position of model y=0 in the top view
    R0 = 170.0                       # sheet x of model y=0 in the right view
    (x0, x1), (y0, y1), (z0, z1) = m["x"], m["y"], m["z"]
    sh.view(s, *FRONT, (X0, Z0), S, "FRONT")
    sh.view(s, *TOP, (X0, Y0), S, "TOP", label_gap=7)
    sh.view(s, *RIGHT, (R0, Z0), S, "RIGHT SIDE")
    sh.view(s, *ISO, (300, 215), 1.25, None, hidden=False)
    sh.ax.text(300 + 1.25 * 35, 215 - 1.25 * 45, "ISOMETRIC (1.25:1)", ha="center", fontsize=FS, color=INK, weight="bold")
    # overall sizes
    sh.dim_h(X0 + S * x0, Z0 + S * z0, X0 + S * x1, Z0 + S * (z1 - m["t_h"]), Z0 + S * z0 - 12, f"{x1 - x0:g}", above=False)
    sh.dim_v(X0 + S * x0, Z0 + S * z0, X0 + S * x0, Z0 + S * z1, X0 - 12, f"{z1 - z0:g}")
    sh.dim_v(X0 + S * x0, Y0 + S * y0, X0 + S * x0, Y0 + S * y1, X0 - 12, f"{y1 - y0:g}")
    # leg thicknesses
    sh.dim_v(X0 + S * x1, Z0 + S * (z1 - m["t_h"]), X0 + S * x1, Z0 + S * z1, X0 + S * x1 + 10, f"{m['t_h']:g}", left=False)
    sh.dim_h(X0 + S * x0, Z0 + S * z0, X0 + S * m["t_v"], Z0 + S * z0, Z0 + S * z0 - 5, f"{m['t_v']:g}", above=False)
    # rib thickness on the right view
    ya, yb = m["rib_y"][0], m["rib_y"][-1]
    sh.dim_h(R0 + S * ya, Z0 + S * (z1 - m["t_h"]), R0 + S * yb, Z0 + S * (z1 - m["t_h"]), Z0 + S * z1 + 8, f"{yb - ya:g} RIB")
    sh.note(275, 128, [f"Overall {x1 - x0:g} × {y1 - y0:g} × {z1 - z0:g} mm, mass {m['mass']:.1f} g in solid PLA",
                       f"Volume {m['vol'] / 1000:.2f} cm³",
                       "Hole positions: sheet 2.", "Rib profile and edge details: sheet 3."], head="NOTES")
    sh.save(HERE / "sheet1_general_arrangement.png")


def sheet2(pdf, s, m):
    sh = Sheet(pdf, "MOUNTING HOLES", 2, 3, "2:1", m)
    S = 2.0
    (x0, x1), (y0, y1), (z0, z1) = m["x"], m["y"], m["z"]
    # top leg, seen from above
    TX, TY = 55.0, 150.0
    sh.view(s, *TOP, (TX, TY), S, "VIEW A — TOP LEG (FROM ABOVE)", hidden=False)
    top_holes = sorted([h for h in m["holes"] if h["axis"][2] > 0.9], key=lambda h: (h["c"][0], h["c"][1]))
    for i, h in enumerate(top_holes):
        cx, cy = TX + S * h["c"][0], TY + S * h["c"][1]; sh.center_mark(cx, cy, S * h["r"])
        sh.ax.text(cx + S * h["r"] + 1, cy + S * h["r"] + 0.5, f"A{i + 1}", fontsize=FS_S, color="#444")
    xs = sorted({round(h["c"][0], 3) for h in top_holes}); ys = sorted({round(h["c"][1], 3) for h in top_holes})
    for j, x in enumerate(xs):     # from the mounting (back) face, datum A
        sh.dim_h(TX + S * x0, TY + S * y1, TX + S * x, TY + S * ys[-1] + S * top_holes[0]["r"], TY + S * y1 + 8 + 8 * j, f"{x - x0:g}")
    for j, y in enumerate(ys):     # from the side face, datum B
        sh.dim_v(TX + S * x1, TY + S * y0, TX + S * xs[-1] + S * top_holes[0]["r"], TY + S * y, TX + S * x1 + 8 + 8 * j, f"{y - y0:g}", left=False)
    h0 = top_holes[-1]
    sh.leader((TX + S * (h0["c"][0] - h0["r"] * 0.7), TY + S * (h0["c"][1] + h0["r"] * 0.7)), TX + S * 26, TY + S * y1 + 30,
              f"{len(top_holes)}× Ø{2 * h0['r']:g} THRU", ha="center")
    sh.leader((TX + S * (x1 - m['fillet_r'] * 0.29), TY + S * (y0 + m['fillet_r'] * 0.29)), TX + S * x1 + 6, TY - 12, f"2× R{m['fillet_r']:g}")
    # vertical leg, seen from the wall side
    BX, BY = 270.0, 245.0            # sheet position of model y=0? (BACK view: screen x = -y)
    T = sh.view(s, *BACK, (BX + S * y1, BY), S, "VIEW B — UPRIGHT LEG (FROM THE WALL)", hidden=False)
    back_holes = sorted([h for h in m["holes"] if h["axis"][0] > 0.9], key=lambda h: (-h["c"][2], h["c"][1]))
    sx = lambda y: BX + S * y1 - S * y  # noqa: E731
    sz = lambda z: BY + S * z           # noqa: E731
    for i, h in enumerate(back_holes):
        cx, cy = sx(h["c"][1]), sz(h["c"][2]); sh.center_mark(cx, cy, S * h["r"])
        sh.ax.text(cx + S * h["r"] + 1, cy + S * h["r"] + 0.5, f"B{i + 1}", fontsize=FS_S, color="#444")
    zs = sorted({round(h["c"][2], 3) for h in back_holes}, reverse=True); ys2 = sorted({round(h["c"][1], 3) for h in back_holes})
    for j, z in enumerate(zs):     # from the top face, datum C
        sh.dim_v(sx(y1), sz(z1), sx(y1) + S * 3, sz(z), sx(y1) - 8 - 8 * j, f"{z1 - z:g}")
    for j, y in enumerate(ys2):    # from the side face y = 0 (on the right in this view), datum B
        sh.dim_h(sx(y0), sz(z0), sx(y), sz(z0) + S * 3, sz(z0) - 8 - 8 * j, f"{y - y0:g}", above=False)
    hb = back_holes[0]
    sh.leader((sx(hb["c"][1]) + S * hb["r"] * 0.7, sz(hb["c"][2]) + S * hb["r"] * 0.7), sx(y0) + 12, sz(z1) + 8,
              f"{len(back_holes)}× Ø{2 * hb['r']:g} THRU")
    # hole table
    tx, ty = 22.0, 108.0
    sh.ax.text(tx, ty + 7, "HOLE TABLE  (origin: top outer corner; X along the top leg, Y across, Z up)", fontsize=FS_S + 0.5, color=INK, weight="bold")
    cols = [("HOLE", 18), ("X", 18), ("Y", 18), ("Z", 18), ("SIZE", 24), ("THROUGH", 42)]
    rowsdata = [(f"A{i + 1}", h, "top leg, along Z") for i, h in enumerate(top_holes)] + [(f"B{i + 1}", h, "upright leg, along X") for i, h in enumerate(back_holes)]
    x = tx
    for name, wdt in cols:
        sh.ax.text(x + 1.5, ty, name, fontsize=FS_S, color=INK, weight="bold", va="center"); x += wdt
    for r, (tag, h, thru) in enumerate(rowsdata):
        yy = ty - 5.2 * (r + 1); x = tx
        vals = [tag, f"{h['c'][0]:.1f}" if h["axis"][0] < 0.9 else "0 → 5", f"{h['c'][1]:.1f}", f"{h['c'][2]:.1f}" if h["axis"][2] < 0.9 else "0 → −5",
                f"Ø{2 * h['r']:g}", thru]
        for (name, wdt), v in zip(cols, vals):
            sh.ax.text(x + 1.5, yy, v, fontsize=FS_S, color=INK, va="center"); x += wdt
        sh.ax.plot([tx, tx + sum(c[1] for c in cols)], [yy + 2.6, yy + 2.6], color=INK, lw=0.3)
    sh.note(22, 52, ["Datum A: mounting (back) face of the upright leg.  Datum B: side face Y = 0.  Datum C: top face.",
                     f"Holes are clearance for M5 screws (Ø{2 * top_holes[0]['r']:g} through, both legs).",
                     "Both hole patterns are symmetric about the bracket's centre plane (Y = 25)."], head="NOTES")
    sh.save(HERE / "sheet2_mounting_holes.png")


def sheet3(pdf, s, m):
    sh = Sheet(pdf, "GUSSET AND EDGE DETAILS", 3, 3, "2:1, detail 8:1", m)
    S = 2.0
    (x0, x1), (y0, y1), (z0, z1) = m["x"], m["y"], m["z"]
    ymid = (m["rib_y"][0] + m["rib_y"][-1]) / 2
    half, polys = section_faces(s, ymid)
    X0, Z0 = 55.0, 230.0
    sh.view(half, *FRONT, (X0, Z0), S, f"SECTION A–A (Y = {ymid:g}, THROUGH THE RIB)", hidden=False)
    for p in polys:   # hatch the cut face
        q = np.column_stack([X0 + S * p[:, 0], Z0 + S * p[:, 1]])
        sh.ax.add_patch(Polygon(q, closed=True, fill=False, hatch="////", lw=0, ec="#333"))
    k = m["rib_k"]; tv, th = m["t_v"], m["t_h"]
    # where the rib's sloped face would meet the legs without fillets (virtual sharps)
    zv = tv - k            # on the upright's inner face x = tv
    xh = k - th            # under the top leg z = -th
    sh.dim_v(X0 + S * tv, Z0 + S * z1, X0 + S * tv, Z0 + S * zv, X0 - 14, f"{z1 - zv:g}")
    sh.dim_h(X0 + S * x0, Z0 + S * z1, X0 + S * xh, Z0 + S * (-th), Z0 + S * z1 + 10, f"{xh - x0:g}")
    sh.ax.text(X0 + S * (xh - 2), Z0 + S * (z1 + 2.5), "(to virtual sharps)", fontsize=FS_S, color="#444", ha="right")
    # 45° angle at the top leg
    cx, cy = X0 + S * xh, Z0 + S * (-th)
    sh.ax.add_patch(Arc((cx, cy), 26, 26, theta1=180, theta2=225, lw=THIN, color=INK))
    sh.ax.text(cx - 17, cy - 6, "45°", fontsize=FS, color=INK, ha="right")
    r = m["fillet_r"]                       # fillet where the slope meets the top leg: centre at (xh + r*tan(22.5°), -th - r)
    fc = np.array([xh + r * np.tan(np.radians(22.5)), -th - r])
    fp = fc + r * np.array([-np.sin(np.radians(22.5)), np.cos(np.radians(22.5))])
    sh.leader((X0 + S * fp[0], Z0 + S * fp[1]), X0 + S * 56, Z0 + S * -16, f"R{r:g} TYP. (both ends)")
    # section line on a small key view
    KX, KY = 205.0, 222.0
    sh.view(s, *RIGHT, (KX, KY), 1.0, None, hidden=False)
    sh.ax.plot([KX + ymid, KX + ymid], [KY + z0 - 6, KY + z1 + 6], color=INK, lw=THIN, ls=(0, (10, 2, 2, 2)))
    for yy, va in ((KY + z1 + 6, "bottom"), (KY + z0 - 6, "top")):
        sh.ax.text(KX + ymid + 2, yy, "A", fontsize=FS, color=INK, weight="bold", va=va)
    sh.ax.text(KX + 25, KY - 64, "KEY: RIGHT SIDE (1:1)", ha="center", fontsize=FS_S + 0.5, color=INK, weight="bold")
    # rib width and its side fillets, from the right side at 2:1
    RX, RY = 290.0, 240.0
    sh.view(s, *RIGHT, (RX, RY), S, "VIEW C — RIB (FROM +X)", hidden=False)
    ya, yb = m["rib_y"][0], m["rib_y"][-1]
    sh.dim_h(RX + S * ya, RY + S * (-th - 12), RX + S * yb, RY + S * (-th - 12), RY + S * (-th - 12) - 8, f"{yb - ya:g}", above=False)
    sh.leader((RX + S * (ya - m["fillet_r"] * 0.3), RY + S * (-th - m["fillet_r"] * 0.3)), RX + S * 2, RY + S * -22, f"R{m['fillet_r']:g} (rib to legs)")
    # detail: the outer corner chamfer, 8:1 window around the corner
    DX, DY, D = 175.0, 128.0, 8.0
    win = ((DX - 2, DY - 4.5 * D), (DX + 4.5 * D, DY + 2))
    sh.view(s, *FRONT, (DX, DY), D, None, hidden=False, smooth=False, clip=win)
    sh.ax.add_patch(Rectangle(win[0], win[1][0] - win[0][0], win[1][1] - win[0][1], fill=False, lw=THIN, ec="#777", ls=(0, (4, 2))))
    c = m["chamfer"]
    sh.dim_h(DX, DY - c * D, DX + c * D, DY, DY + 10, f"{c:g}")
    sh.leader((DX + c * D * 0.5, DY - c * D * 0.5), DX + 46, DY - 14, f"{c:g} × 45°  ALL OUTER EDGES")
    sh.ax.text(DX + 2.25 * D, win[0][1] - 4, "DETAIL D — OUTER CORNER (8:1)", ha="center", va="top", fontsize=FS, color=INK, weight="bold")
    sh.note(20, 62, [f"Rib {yb - ya:g} mm thick on the centre plane, sloped face at 45°, blended into both legs with R{m['fillet_r']:g} fillets.",
                     f"Inner corner between the legs R{m['fillet_r']:g}; free corners of both legs R{m['fillet_r']:g} in plan.",
                     f"All outer edges chamfered {c:g} × 45° (print-friendly edge break)."], head="NOTES")
    sh.save(HERE / "sheet3_gusset_details.png")


def main():
    s = single_solid(load_step(STEP))
    m = measure(s)
    print({k: (v if not isinstance(v, list) else len(v)) for k, v in m.items() if k not in ("holes",)}, "holes", len(m["holes"]))
    out = HERE / "PART1_Bracket_STRONG_drawings.pdf"
    with PdfPages(out) as pdf:
        sheet1(pdf, s, m); sheet2(pdf, s, m); sheet3(pdf, s, m)
    print("wrote", out)


if __name__ == "__main__":
    main()
