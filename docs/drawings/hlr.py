"""Hidden-line projection of a solid for technical drawings (OpenCascade HLR).

project(shape, view_dir, x_dir) -> {"visible": [polyline], "hidden": [polyline], "smooth": [polyline]}
Each polyline is an (n, 2) array in drawing units (mm, model scale), x to the right, y up.
view_dir points from the part toward the viewer.
"""
from __future__ import annotations

import numpy as np
import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def _polylines(compound, deflection=0.02):
    out = []
    if compound is None or compound.IsNull():
        return out
    exp = TopExp_Explorer(compound, TopAbs_EDGE)
    while exp.More():
        e = TopoDS.Edge_s(exp.Current())
        c = BRepAdaptor_Curve(e)
        d = GCPnts_QuasiUniformDeflection(c, deflection)
        if d.IsDone() and d.NbPoints() > 1:
            out.append(np.array([[d.Value(i).X(), d.Value(i).Y()] for i in range(1, d.NbPoints() + 1)]))
        exp.Next()
    return out


def project(shape, view_dir, x_dir):
    s = shape.wrapped if hasattr(shape, "wrapped") else shape
    algo = HLRBRep_Algo()
    algo.Add(s)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*view_dir), gp_Dir(*x_dir))))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    vis = _polylines(h.VCompound()) + _polylines(h.OutLineVCompound())
    hid = _polylines(h.HCompound()) + _polylines(h.OutLineHCompound())
    smooth = _polylines(h.Rg1LineVCompound())   # tangent edges (fillets), drawn thin
    return {"visible": vis, "hidden": hid, "smooth": smooth}


def to_screen(p, view_dir, x_dir):
    """Model point -> drawing coordinates for the same projector (for placing dimensions)."""
    n = np.asarray(view_dir, float); n /= np.linalg.norm(n)
    x = np.asarray(x_dir, float); x = x - n * (x @ n); x /= np.linalg.norm(x)
    y = np.cross(n, x)
    p = np.asarray(p, float)
    return np.array([p @ x, p @ y])
