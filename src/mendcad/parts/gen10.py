"""Ten harder generated parts (see README "Parts").

Harder than the first set in two ways:
- Load inference: torques (force couples), several simultaneous loads, contact-only supports, clamped
  bores, and layouts where which end is held and which is loaded only shows in where it cracked.
- Reinforcement: the mass cap is 1.05x an already efficient reference (fillets, tapers, gussets), and
  keep-outs stop the part being thickened where it is easiest.

Each part's force is calibrated so FEA puts the weak part at a safety factor of about 1.
"""

from __future__ import annotations

import math

import cadquery as cq
import numpy as np

from ._common import box, cyl, xy_prism, xz_prism
from ._gen import GenPart, box_region, cyl_region, hole, plane

UP = (0, 0, 1)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _fillet_z_edges_near(wp: cq.Workplane, pts, r: float, tol: float = 0.3) -> cq.Workplane:
    """Fillet the edges parallel to Z that pass through any of the given (x, y) points."""
    sel = None
    for x, y in pts:
        s = wp.edges("|Z").edges(cq.selectors.BoxSelector((x - tol, y - tol, -1e3), (x + tol, y + tol, 1e3)))
        sel = s if sel is None else sel.add(s)
    return sel.fillet(r)


def _fillet_y_edges_near(wp: cq.Workplane, pts, r: float, tol: float = 0.3) -> cq.Workplane:
    """Fillet the edges parallel to Y that pass through any of the given (x, z) points."""
    sel = None
    for x, z in pts:
        s = wp.edges("|Y").edges(cq.selectors.BoxSelector((x - tol, -1e3, z - tol), (x + tol, 1e3, z + tol)))
        sel = s if sel is None else sel.add(s)
    return sel.fillet(r)


# ---------------------------------------------------------------------------------------------- 1
class ClevisBracket(GenPart):
    """Clevis bolted to a table: two ears carry a pin pulled sideways, up and slightly along the pin."""
    part_id = "clevis_bracket"
    weak_params = {"tb": 4.0, "te": 3.0, "wb": 10.0, "re": 10.0}
    strong_params = {"tb": 5.5, "te": 4.0, "wb": 16.0, "re": 11.0}
    thickness_params = ("tb", "te")
    crack_normal_hint = (0.0, 0.0, 1.0)
    G, HC, PIN_R, BX, BY, HX, HR, BASE_MAX = 12.0, 30.0, 4.0, 28.0, 15.0, 22.0, 2.75, 6.0
    FORCE_N = 375.0
    frame_note = "the table is the plane Z=0 with the part on +Z; the pin runs along Y through (x=0, z=30)"

    def build(self, tb, te, wb, re):
        body = box((-self.BX, -self.BY, 0), (self.BX, self.BY, tb))
        prof = [(-wb, tb - 0.01), (wb, tb - 0.01), (re, self.HC), (-re, self.HC)]
        for y0 in (self.G / 2, -self.G / 2 - te):
            ear = xz_prism(prof, y0, y0 + te).union(cyl(re, (0, y0, self.HC), (0, y0 + te, self.HC)))
            body = body.union(ear)
        body = body.cut(cyl(self.PIN_R, (0, -self.BY - 1, self.HC), (0, self.BY + 1, self.HC)))
        for x in (-self.HX, self.HX):
            body = body.cut(cyl(self.HR, (x, 0, -1), (x, 0, 20)))
        return body

    @property
    def interface_specs(self):
        return [hole("bolt_left", (-self.HX, 0, 0), UP, self.HR), hole("bolt_right", (self.HX, 0, 0), UP, self.HR),
                hole("pin_bore", (0, 0, self.HC), (0, 1, 0), self.PIN_R),
                plane("ear_inner_a", (0, self.G / 2, 0), (0, 1, 0)), plane("ear_inner_b", (0, -self.G / 2, 0), (0, 1, 0)),
                plane("base_face", (0, 0, 0), UP)]

    def loads(self):
        fixed = [cyl_region((x, 0, 3), UP, self.HR, 4) for x in (-self.HX, self.HX)]
        load = [cyl_region((0, 0, self.HC), (0, 1, 0), self.PIN_R, self.BY)]
        a = math.radians(55)
        f = self.FORCE_N * _unit([math.sin(a), 0.22, math.cos(a)])
        table = [(box_region((-self.BX - 1, -self.BY - 1, -0.3), (self.BX + 1, self.BY + 1, 0.3)), 2)]
        return fixed, load, f, table, []

    def limits(self):
        top = self.HC + 11.0
        ko = [cyl_region((x, 0, (self.BASE_MAX + 0.05 + top) / 2), UP, 5.0, (top - self.BASE_MAX - 0.05) / 2)
              for x in (-self.HX, self.HX)]
        ko.append(box_region((-self.BX - 1, -self.G / 2 + 0.05, self.BASE_MAX + 0.05), (self.BX + 1, self.G / 2 - 0.05, top + 1)))
        return (-self.BX, -self.BY, 0.0), (self.BX, self.BY, top), ko

    constraints_text = (
        "- Keep both small holes, the cross bore through the two upright plates, the flat underside, and the "
        "two facing inner surfaces of the plates exactly as they are (the gap between them must stay 12 mm).\n"
        "- Stay inside the original's bounding box, except that the part may grow up by 1 mm.\n"
        "- The plate the two small holes pass through may be at most 6 mm thick within 5 mm of either hole's axis, "
        "with nothing above that level there (fastener heads).\n"
        "- Nothing may enter the gap between the two upright plates above 6 mm (another part sits there).")


# ---------------------------------------------------------------------------------------------- 2
class MotorMount(GenPart):
    """Angle bracket carrying a motor on its upright face: weight, the cantilever moment of the motor body
    behind the plate (a couple on the top and bottom screws) and the motor's reaction torque."""
    part_id = "motor_mount"
    weak_params = {"tp": 3.5, "tb": 4.0, "gusset": 0.0, "fillet": 0.0}
    strong_params = {"tp": 4.5, "tb": 4.5, "gusset": 3.5, "fillet": 3.0}
    thickness_params = ("tp", "tb")
    crack_normal_hint = (0.0, 0.0, 1.0)
    BXL, BY, H, BC, PILOT, SR, SP, BHX, BHY, BHR = 40.0, 25.0, 52.0, 31.0, 11.2, 1.7, 15.5, 30.0, 14.0, 2.75
    FORCE_N = 43.0
    frame_note = ("the table is the plane Z=0; the upright plate's motor face is the plane X=0 with the bracket "
                  "on +X; the motor shaft axis is X through (y=0, z=31)")

    def build(self, tp, tb, gusset, fillet):
        body = box((0, -self.BY, 0), (self.BXL, self.BY, tb)).union(box((0, -self.BY, 0), (tp, self.BY, self.H)))
        if fillet > 0:
            body = _fillet_y_edges_near(body, [(tp, tb)], fillet)
        if gusset > 0:
            tri = [(tp - 0.5, tb - 0.5), (self.BXL - 4, tb - 0.5), (tp - 0.5, self.H - 7)]
            for y0 in (self.BY - gusset, -self.BY):
                body = body.union(xz_prism(tri, y0, y0 + gusset))
        body = body.cut(cyl(self.PILOT, (-1, 0, self.BC), (tp + 1, 0, self.BC)))
        for y in (-self.SP, self.SP):
            for z in (self.BC - self.SP, self.BC + self.SP):
                body = body.cut(cyl(self.SR, (-1, y, z), (self.BXL, y, z)))
        for y in (-self.BHY, self.BHY):
            body = body.cut(cyl(self.BHR, (self.BHX, y, -1), (self.BHX, y, 20)))
        return body

    def _screws(self):
        return [(y, z) for y in (-self.SP, self.SP) for z in (self.BC - self.SP, self.BC + self.SP)]

    @property
    def interface_specs(self):
        out = [hole(f"motor_screw_{i}", (0, y, z), (1, 0, 0), self.SR) for i, (y, z) in enumerate(self._screws())]
        out += [hole("pilot_bore", (0, 0, self.BC), (1, 0, 0), self.PILOT), plane("motor_face", (0, 0, 0), (1, 0, 0)),
                hole("base_bolt_a", (self.BHX, -self.BHY, 0), UP, self.BHR), hole("base_bolt_b", (self.BHX, self.BHY, 0), UP, self.BHR),
                plane("base_face", (0, 0, 0), UP)]
        return out

    def loads(self):
        reg = lambda y, z: cyl_region((2.0, y, z), (1, 0, 0), self.SR, 2.6)  # noqa: E731
        fixed = [cyl_region((self.BHX, y, 2.5), UP, self.BHR, 3.0) for y in (-self.BHY, self.BHY)]
        load = [reg(y, z) for y, z in self._screws()]
        W = self.FORCE_N
        f = [0.0, 0.0, -W]
        top = [reg(y, self.BC + self.SP) for y in (-self.SP, self.SP)]
        bot = [reg(y, self.BC - self.SP) for y in (-self.SP, self.SP)]
        plus = [reg(self.SP, z) for z in (self.BC - self.SP, self.BC + self.SP)]
        minus = [reg(-self.SP, z) for z in (self.BC - self.SP, self.BC + self.SP)]
        moment = 2.6 * W   # motor body overhang ~40 mm behind the face over the 31 mm screw spacing
        torque = 1.2 * W
        extra = [(top, [-moment, 0, 0]), (bot, [moment, 0, 0]), (plus, [0, 0, torque]), (minus, [0, 0, -torque])]
        table = [(box_region((-1, -self.BY - 1, -0.3), (self.BXL + 1, self.BY + 1, 0.3)), 2)]
        return fixed, load, f, table, extra

    def limits(self):
        ko = [cyl_region(((self.BXL + 4.5) / 2 + 0.05, y, z), (1, 0, 0), 3.5, (self.BXL - 4.5) / 2) for y, z in self._screws()]
        ko.append(cyl_region(((self.BXL + 5) / 2, 0, self.BC), (1, 0, 0), self.PILOT + 1.5, (self.BXL - 5) / 2))
        ko += [cyl_region((self.BHX, y, (5.05 + self.H) / 2), UP, 5.0, (self.H - 5.05) / 2) for y in (-self.BHY, self.BHY)]
        return (0.0, -self.BY, 0.0), (self.BXL, self.BY, self.H), ko

    constraints_text = (
        "- Keep the large bore, the four small holes around it and the flat face they pass through exactly as "
        "they are, and likewise the two holes in the bottom plate and the flat underside.\n"
        "- Stay inside the original's bounding box.\n"
        "- On the side away from the four small holes' flat face, keep a clear column 7 mm across around each of "
        "those holes from 4.5 mm off that face outward, and a clear column around the large bore (fastener "
        "heads and other parts need the space).\n"
        "- The bottom plate may be at most 5 mm thick within 5 mm of either of its holes, with nothing above "
        "that level there.")


# ---------------------------------------------------------------------------------------------- 3
class PipeSaddle(GenPart):
    """Saddle clamp holding a pipe against a wall: the pipe pushes off the wall and sideways (water hammer)."""
    part_id = "pipe_saddle"
    weak_params = {"t": 2.0, "te": 2.5, "fillet": 0.0}
    strong_params = {"t": 2.8, "te": 3.2, "fillet": 2.5}
    thickness_params = ("t", "te")
    RP, BY, HX, HR, EX, BASE_MAX = 10.0, 8.0, 20.5, 2.2, 26.0, 4.0
    FORCE_N = 270.0
    frame_note = "the wall is the plane Z=0 with the part on +Z; the pipe axis is Y through (x=0, z=10)"

    def build(self, t, te, fillet):
        R, ro = self.RP, self.RP + t
        outer = cyl(ro, (0, -self.BY, R), (0, self.BY, R)).union(box((-ro, -self.BY, 0), (ro, self.BY, R)))
        ears = box((-self.EX, -self.BY, 0), (self.EX, self.BY, te))
        body = outer.union(ears).cut(box((-R, -self.BY - 1, -5), (R, self.BY + 1, R)))
        body = body.cut(box((-self.EX - 1, -self.BY - 1, -5), (self.EX + 1, self.BY + 1, 0)))
        body = body.cut(cyl(R, (0, -self.BY - 1, R), (0, self.BY + 1, R)))
        if fillet > 0:
            body = _fillet_y_edges_near(body, [(-ro, te), (ro, te)], fillet)
        for x in (-self.HX, self.HX):
            body = body.cut(cyl(self.HR, (x, 0, -1), (x, 0, 10)))
        return body

    @property
    def interface_specs(self):
        return [hole("pipe_seat", (0, 0, self.RP), (0, 1, 0), self.RP),
                hole("screw_left", (-self.HX, 0, 0), UP, self.HR), hole("screw_right", (self.HX, 0, 0), UP, self.HR),
                plane("wall_face", (0, 0, 0), UP)]

    def loads(self):
        fixed = [cyl_region((x, 0, 1.5), UP, self.HR, 2.5) for x in (-self.HX, self.HX)]
        load = [cyl_region((0, 0, self.RP), (0, 1, 0), self.RP, self.BY)]
        f = self.FORCE_N * _unit([0.55, 0.12, 1.0])
        wall = [(box_region((-self.EX - 1, -self.BY - 1, -0.3), (self.EX + 1, self.BY + 1, 0.3)), 2)]
        return fixed, load, f, wall, []

    def limits(self):
        top = 2 * self.RP + 4.0
        ko = [cyl_region((0, 0, self.RP), (0, 1, 0), self.RP - 0.05, self.BY + 1),
              box_region((-self.RP + 0.05, -self.BY - 1, 0), (self.RP - 0.05, self.BY + 1, self.RP))]
        ko += [cyl_region((x, 0, (self.BASE_MAX + 0.05 + top) / 2), UP, 4.5, (top - self.BASE_MAX - 0.05) / 2) for x in (-self.HX, self.HX)]
        return (-self.EX, -self.BY, 0.0), (self.EX, self.BY, top), ko

    constraints_text = (
        "- Keep the curved seat, both small holes and the flat underside exactly as they are.\n"
        "- Stay inside the original's width and length, and no more than 24 mm tall.\n"
        "- Nothing inside the seat's circle or between the seat and the underside (another part is there).\n"
        "- At most 4 mm thick within 4.5 mm of either small hole, nothing above that there (screw heads).")


# ---------------------------------------------------------------------------------------------- 4
class Bellcrank(GenPart):
    """L-shaped bellcrank on a fixed pivot pin. One arm's link pushes; the other arm's link holds it."""
    part_id = "bellcrank"
    weak_params = {"wa": 7.0, "wb": 5.5, "root": 0.0}
    strong_params = {"wa": 8.0, "wb": 7.0, "root": 4.0}
    thickness_params = ("wa", "wb")
    T, RP, RB, PB, AX, BYP, HE, RE = 6.0, 8.0, 6.0, 4.0, -32.0, 26.0, 2.5, 6.0
    FORCE_N = 82.0
    frame_note = "the pivot pin is the Z axis through the origin, the plate's underside is Z=0"

    def build(self, wa, wb, root):
        T = self.T
        body = cyl(self.RP, (0, 0, 0), (0, 0, T))
        # arm A along -X, arm B along +Y; `root` widens each arm at the boss (taper), the tip stays as is
        a = xy_prism([(0, -wa / 2 - root), (self.AX, -wa / 2), (self.AX, wa / 2), (0, wa / 2 + root)], 0, T)
        b = xy_prism([(-wb / 2 - root, 0), (wb / 2 + root, 0), (wb / 2, self.BYP), (-wb / 2, self.BYP)], 0, T)
        body = body.union(a).union(b)
        body = body.union(cyl(self.RE, (self.AX, 0, 0), (self.AX, 0, T))).union(cyl(self.RE, (0, self.BYP, 0), (0, self.BYP, T)))
        body = body.cut(cyl(self.PB, (0, 0, -1), (0, 0, T + 1)))
        body = body.cut(cyl(self.HE, (self.AX, 0, -1), (self.AX, 0, T + 1))).cut(cyl(self.HE, (0, self.BYP, -1), (0, self.BYP, T + 1)))
        return body

    @property
    def interface_specs(self):
        return [hole("pivot", (0, 0, 0), UP, self.PB), hole("end_a", (self.AX, 0, 0), UP, self.HE),
                hole("end_b", (0, self.BYP, 0), UP, self.HE), plane("underside", (0, 0, 0), UP), plane("top", (0, 0, self.T), UP)]

    def loads(self):
        fixed = [cyl_region((0, 0, self.T / 2), UP, self.PB, self.T / 2 + 0.5)]
        load = [cyl_region((self.AX, 0, self.T / 2), UP, self.HE, self.T / 2 + 0.5)]
        f = [0.0, -self.FORCE_N, 0.0]
        link_b = [(cyl_region((0, self.BYP, self.T / 2), UP, self.HE, self.T / 2 + 0.5), 0)]
        return fixed, load, f, link_b, []

    def limits(self):
        ko = [cyl_region((x, y, self.T + 4.05), UP, self.RE + 1.5, 4.0) for x, y in ((self.AX, 0), (0, self.BYP))]
        ko += [cyl_region((x, y, -4.05), UP, self.RE + 1.5, 4.0) for x, y in ((self.AX, 0), (0, self.BYP))]
        return (self.AX - self.RE, -self.RP, 0.0), (self.RP, self.BYP + self.RE, self.T), ko

    constraints_text = (
        "- Keep all three holes and the two flat faces exactly as they are (same thickness).\n"
        "- Stay inside the original's bounding box.")


# ---------------------------------------------------------------------------------------------- 5
class LiftingLug(GenPart):
    """Pad eye bolted on top of a machine. The sling pulls at an angle, partly out of the eye's plane."""
    part_id = "lifting_lug"
    weak_params = {"tb": 5.0, "t": 4.0, "wl": 11.0, "re": 10.0}
    strong_params = {"tb": 5.5, "t": 5.5, "wl": 14.0, "re": 12.0}
    thickness_params = ("tb", "t")
    crack_normal_hint = (0.0, 0.0, 1.0)
    BX, BY, HC, ER, HX, HY, HR, BASE_MAX = 25.0, 12.0, 32.0, 5.0, 19.0, 8.0, 2.75, 6.0
    FORCE_N = 310.0
    frame_note = "the machine top is the plane Z=0 with the part on +Z; the eye's axis is Y through (x=0, z=32)"

    def build(self, tb, t, wl, re):
        body = box((-self.BX, -self.BY, 0), (self.BX, self.BY, tb))
        lug = xz_prism([(-wl, tb - 0.01), (wl, tb - 0.01), (re, self.HC), (-re, self.HC)], -t / 2, t / 2)
        lug = lug.union(cyl(re, (0, -t / 2, self.HC), (0, t / 2, self.HC)))
        body = body.union(lug).cut(cyl(self.ER, (0, -self.BY, self.HC), (0, self.BY, self.HC)))
        for x in (-self.HX, self.HX):
            for y in (-self.HY, self.HY):
                body = body.cut(cyl(self.HR, (x, y, -1), (x, y, 20)))
        return body

    def _holes(self):
        return [(x, y) for x in (-self.HX, self.HX) for y in (-self.HY, self.HY)]

    @property
    def interface_specs(self):
        return ([hole(f"bolt_{i}", (x, y, 0), UP, self.HR) for i, (x, y) in enumerate(self._holes())]
                + [hole("eye", (0, 0, self.HC), (0, 1, 0), self.ER), plane("base_face", (0, 0, 0), UP)])

    def loads(self):
        fixed = [cyl_region((x, y, 3), UP, self.HR, 4) for x, y in self._holes()]
        load = [cyl_region((0, 0, self.HC), (0, 1, 0), self.ER, 6)]
        a, b = math.radians(40), math.radians(15)
        f = self.FORCE_N * _unit([-math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)])
        top = [(box_region((-self.BX - 1, -self.BY - 1, -0.3), (self.BX + 1, self.BY + 1, 0.3)), 2)]
        return fixed, load, f, top, []

    def limits(self):
        top = self.HC + 13.0
        ko = [cyl_region((x, y, (self.BASE_MAX + 0.05 + top) / 2), UP, 4.5, (top - self.BASE_MAX - 0.05) / 2) for x, y in self._holes()]
        ko += [cyl_region((0, s * 7.0, self.HC), (0, 1, 0), 13.5, 3.0) for s in (-1, 1)]  # shackle jaws: <= 8 mm at the eye
        return (-self.BX, -self.BY, 0.0), (self.BX, self.BY, top), ko

    constraints_text = (
        "- Keep the four small holes, the large cross hole and the flat underside exactly as they are.\n"
        "- Stay inside the original's footprint and no more than 45 mm tall.\n"
        "- At most 6 mm thick within 4.5 mm of any small hole, nothing above that there (bolt heads).\n"
        "- Around the large cross hole, the plate may be at most 8 mm thick (what goes through it is that wide).")


# ---------------------------------------------------------------------------------------------- 6
class HingeLeaf(GenPart):
    """Frame-side leaf of a door hinge, screwed to the frame. The upper knuckle carries the door's pull."""
    part_id = "hinge_leaf"
    weak_params = {"tl": 1.8, "wt": 1.4, "fillet": 0.0, "dbl": 0.0}
    strong_params = {"tl": 2.4, "wt": 3.6, "fillet": 1.5, "dbl": 0.0}
    thickness_params = ("tl", "wt")
    KX, KY, KR, PR, KZ, LX, LZ, SX, SR = -4.5, 4.0, 4.0, 2.2, 12.0, 36.0, 30.0, 24.0, 2.1
    FORCE_N = 38.0
    frame_note = "the door frame is the plane Y=0 with the leaf on +Y; the hinge pin is the Z axis through (x=-4.5, y=4)"

    def build(self, tl, wt, fillet, dbl):
        body = box((0, 0, -self.LZ), (self.LX, tl, self.LZ))
        if dbl > tl:  # doubler plate on the leaf next to the upper knuckle, short of the screw heads
            body = body.union(box((0, 0, 4.0), (16.0, dbl, self.LZ)))
        for z0, z1 in ((-self.LZ, -self.KZ), (self.KZ, self.LZ)):
            body = body.union(cyl(self.KR, (self.KX, self.KY, z0), (self.KX, self.KY, z1)))
            body = body.union(box((self.KX, 0, z0), (1.0, wt, z1)))   # neck from knuckle to leaf
        if fillet > 0:
            try:
                body = body.edges("|Z").edges(cq.selectors.BoxSelector((-0.5, wt - 0.2, -50), (1.5, wt + 0.2, 50))).fillet(fillet)
            except Exception:  # noqa: BLE001
                pass
        body = body.cut(cyl(self.PR, (self.KX, self.KY, -self.LZ - 1), (self.KX, self.KY, self.LZ + 1)))
        for z in (-20, 0, 20):
            body = body.cut(cyl(self.SR, (self.SX, -1, z), (self.SX, 20, z)))
        return body

    @property
    def interface_specs(self):
        return ([hole("pin_bore", (self.KX, self.KY, 0), UP, self.PR), plane("frame_face", (0, 0, 0), (0, 1, 0)),
                 plane("knuckle_end_low", (0, 0, -self.KZ), UP), plane("knuckle_end_high", (0, 0, self.KZ), UP)]
                + [hole(f"screw_{i}", (self.SX, 0, z), (0, 1, 0), self.SR) for i, z in enumerate((-20, 0, 20))])

    def loads(self):
        fixed = [cyl_region((self.SX, 1.0, z), (0, 1, 0), self.SR, 2.0) for z in (-20, 0, 20)]
        load = [cyl_region((self.KX, self.KY, (self.KZ + self.LZ) / 2), UP, self.PR, (self.LZ - self.KZ) / 2)]
        f = self.FORCE_N * _unit([0.15, 1.0, -0.35])
        frame = [(box_region((self.SX + 4.0, -0.3, -self.LZ - 1), (self.LX + 1, 0.3, self.LZ + 1)), 1)]  # far edge bears on the frame
        return fixed, load, f, frame, []

    def limits(self):
        ko = [cyl_region((self.KX, self.KY, 0), UP, self.KR + 0.45, self.KZ - 0.3),
              box_region((1.0, 2.45, -self.LZ - 1), (self.LX + 1, 9.0, self.LZ + 1))]   # the leaf sits in a 2.4 mm mortise
        return (self.KX - self.KR, 0.0, -self.LZ), (self.LX, self.KY + self.KR, self.LZ), ko

    constraints_text = (
        "- Keep the pin bore, the three screw holes, the flat back face and the two inner end faces of the "
        "rounded parts exactly as they are.\n"
        "- Stay inside the original's bounding box.\n"
        "- Keep the gap between the two rounded parts clear, 4.45 mm around the bore axis (another part turns "
        "there).\n"
        "- Apart from a 1 mm strip along the plate's edge next to the rounded parts, nothing may stand more "
        "than 2.4 mm off the back face: the plate sits in a 2.4 mm recess.")


# ---------------------------------------------------------------------------------------------- 7
class BarClampArm(GenPart):
    """Accessory arm clamped on a 22 mm bar. A device on an offset pad: weight, braking surge and the
    torsion of the offset."""
    part_id = "bar_clamp_arm"
    weak_params = {"tr": 3.5, "hr": 7.0, "ht": 7.0, "dzr": 0.0, "dze": 0.0}
    strong_params = {"tr": 4.0, "hr": 12.0, "ht": 8.0, "dzr": -1.0, "dze": -2.0}
    thickness_params = ("tr", "hr", "ht")
    BR, W, XE, PX0, PX1, PY0, PY1, PT, PH = 11.0, 6.0, 48.5, 48.0, 68.0, -9.0, 11.0, 4.0, 1.7
    FORCE_N = 100.0
    frame_note = "the bar is the Y axis through the origin; the arm runs along +X"

    def build(self, tr, hr, ht, dzr, dze):
        ro = self.BR + tr
        ring = cyl(ro, (0, -self.W - 2, 0), (0, self.W + 2, 0))
        # arm section: height hr at the ring and ht at the pad, centred dzr / dze off the pad's mid-plane
        arm = xz_prism([(ro - 2.0, dzr - hr / 2), (self.XE, dze - ht / 2), (self.XE, dze + ht / 2), (ro - 2.0, dzr + hr / 2)],
                       -self.W, self.W)
        pad = box((self.PX0, self.PY0, -self.PT / 2), (self.PX1, self.PY1, self.PT / 2))
        body = ring.union(arm).union(pad).cut(cyl(self.BR, (0, -20, 0), (0, 20, 0)))
        for y in (-4.0, 6.0):
            body = body.cut(cyl(self.PH, (62.0, y, -5), (62.0, y, 5)))
        return body

    @property
    def interface_specs(self):
        return [hole("bar_bore", (0, 0, 0), (0, 1, 0), self.BR), hole("pad_hole_a", (62, -4, 0), UP, self.PH),
                hole("pad_hole_b", (62, 6, 0), UP, self.PH), plane("pad_face", (0, 0, self.PT / 2), UP)]

    def loads(self):
        fixed = [cyl_region((0, 0, 0), (0, 1, 0), self.BR, self.W + 2.5)]
        load = [cyl_region((62, y, 0), UP, self.PH, 3.0) for y in (-4.0, 6.0)]
        f = self.FORCE_N * _unit([0.45, 0.0, -1.0])
        return fixed, load, f, [], []

    def limits(self):
        ko = [box_region((self.PX0 + 1.0, self.PY0 - 0.5, self.PT / 2 + 0.05), (self.PX1 + 0.5, self.PY1 + 0.5, 20))]
        r = self.BR + 5.0
        return (-r, min(self.PY0, -self.W - 2), -r), (self.PX1, max(self.PY1, self.W + 2), r), ko

    constraints_text = (
        "- Keep the large bore, the two small holes and the flat face they open onto exactly as they are.\n"
        "- Stay inside the original's bounding box, except that the ring may grow outward by up to 1.5 mm; "
        "nothing above the flat face with the two small holes (another part sits on it).")


# ---------------------------------------------------------------------------------------------- 8
class ShaftCoupler(GenPart):
    """Flange hub on a D-shaft, driving through three bolts: pure torque, with a set-screw hole in the hub."""
    part_id = "shaft_coupler"
    weak_params = {"rh": 7.0, "tf": 4.0, "fillet": 0.0}
    strong_params = {"rh": 9.0, "tf": 5.0, "fillet": 2.5}
    thickness_params = ("rh", "tf")
    RF, HL, BR, DF, BOLT_R, BOLT_PCD, SS_R, SS_Z = 26.0, 24.0, 4.0, 3.3, 2.2, 19.0, 1.5, 16.0
    ANG = (90.0, 210.0, 330.0)
    FORCE_N = 345.0  # per bolt, tangential
    frame_note = "the shaft is the Z axis; the flange's underside is Z=0"

    def build(self, rh, tf, fillet):
        body = cyl(self.RF, (0, 0, 0), (0, 0, tf)).union(cyl(rh, (0, 0, 0), (0, 0, self.HL)))
        if fillet > 0:
            body = body.edges(cq.selectors.BoxSelector((-rh - 0.3, -rh - 0.3, tf - 0.3), (rh + 0.3, rh + 0.3, tf + 0.3))).fillet(fillet)
        d = cyl(self.BR, (0, 0, -1), (0, 0, self.HL + 1)).cut(box((self.DF, -5, -2), (5, 5, self.HL + 2)))
        body = body.cut(d)
        body = body.cut(cyl(self.SS_R, (0, 0, self.SS_Z), (rh + 2, 0, self.SS_Z)))
        for a in self.ANG:
            x, y = self.BOLT_PCD * math.cos(math.radians(a)), self.BOLT_PCD * math.sin(math.radians(a))
            body = body.cut(cyl(self.BOLT_R, (x, y, -1), (x, y, 10)))
        return body

    def _bolt(self, a):
        return self.BOLT_PCD * math.cos(math.radians(a)), self.BOLT_PCD * math.sin(math.radians(a))

    @property
    def interface_specs(self):
        return ([hole("bore", (0, 0, 0), UP, self.BR), plane("bore_flat", (self.DF, 0, 0), (1, 0, 0)),
                 hole("set_screw", (5, 0, self.SS_Z), (1, 0, 0), self.SS_R), plane("flange_face", (0, 0, 0), UP)]
                + [hole(f"bolt_{i}", (*self._bolt(a), 0), UP, self.BOLT_R) for i, a in enumerate(self.ANG)])

    def loads(self):
        fixed = [cyl_region((0, 0, self.HL / 2), UP, self.BR, self.HL / 2 + 0.5), box_region((self.DF - 0.3, -2.5, -0.5), (self.DF + 0.3, 2.5, self.HL + 0.5))]
        regs = [[cyl_region((*self._bolt(a), 2.5), UP, self.BOLT_R, 3.0)] for a in self.ANG]
        tan = [self.FORCE_N * np.array([-math.sin(math.radians(a)), math.cos(math.radians(a)), 0.0]) for a in self.ANG]
        return fixed, regs[0], tan[0], [], [(regs[1], tan[1].tolist()), (regs[2], tan[2].tolist())]

    def limits(self):
        ko = [cyl_region((*self._bolt(a), (6.05 + self.HL) / 2), UP, 4.5, (self.HL - 6.05) / 2) for a in self.ANG]
        ko.append(cyl_region(((10.05 + self.RF) / 2, 0, self.SS_Z), (1, 0, 0), 3.0, (self.RF - 10.05) / 2))
        return (-self.RF, -self.RF, 0.0), (self.RF, self.RF, self.HL), ko

    constraints_text = (
        "- Keep the D-shaped bore (with its flat), the small radial hole, the three holes in the disc and the "
        "disc's flat underside exactly as they are.\n"
        "- Stay inside the original's bounding box.\n"
        "- At most 6 mm thick within 4.5 mm of each of the three disc holes, nothing above that there.\n"
        "- Keep a clear line 6 mm across in front of the small radial hole from 10 mm off the axis outward "
        "(a tool goes in there).")


# ---------------------------------------------------------------------------------------------- 9
class SnapHook(GenPart):
    """Cantilever snap-fit hook screwed to a panel. The mating part rides down its ramp."""
    part_id = "snap_hook"
    weak_params = {"t0": 1.8, "t1": 1.8, "fillet": 0.0}
    strong_params = {"t0": 2.6, "t1": 1.8, "fillet": 0.0}
    thickness_params = ("t0", "t1")
    crack_normal_hint = (1.0, 0.0, 0.0)
    L, W, LIP_X, LIP_H, TIP = 26.0, 4.0, 21.0, 3.2, 27.5
    FORCE_N = 8.5
    frame_note = "the panel is the plane X=-10 with the part on +X; the hook's beam runs along +X"

    def build(self, t0, t1, fillet):
        base = box((-10, -5, -4), (0.01, 5, t0))   # top flush with the beam's root
        t_lip = 1.8
        beam = xz_prism([(0, 0), (self.LIP_X, 0), (self.LIP_X, t_lip), (14.0, t1), (0, t0)], -self.W, self.W)
        lip = xz_prism([(self.LIP_X, 0), (self.TIP, 0), (self.LIP_X, t_lip + self.LIP_H)], -self.W, self.W)
        body = base.union(beam).union(lip)
        if fillet > 0:
            body = _fillet_y_edges_near(body, [(0.0, t0)], fillet)
        body = body.cut(cyl(1.6, (-11, 0, -1.2), (1, 0, -1.2)))
        return body

    @property
    def interface_specs(self):
        return [hole("screw", (-10, 0, -1.2), (1, 0, 0), 1.6), plane("panel_face", (-10, 0, 0), (1, 0, 0)),
                plane("catch_face", (self.LIP_X, 0, 0), (1, 0, 0))]

    def loads(self):
        fixed = [cyl_region((-6, 0, -1.2), (1, 0, 0), 1.6, 4.5)]
        nrm = _unit([self.LIP_H + 1.8, 0, self.TIP - self.LIP_X])  # outward normal of the ramp
        c = np.array([(self.LIP_X + self.TIP) / 2, 0, (1.8 + self.LIP_H) / 2])
        load = [cyl_region(c.tolist(), (0, 1, 0), 2.2, self.W + 0.5)]
        f = self.FORCE_N * _unit([-0.35, 0.0, -1.0])
        panel = [(box_region((-10.3, -6, -5), (-9.7, 6, 6)), 0)]
        return fixed, load, f, panel, []

    def limits(self):
        ko = [box_region((2.0, -6, -4), (self.TIP + 1, 6, -0.05)),        # room to flex
              box_region((15.0, -6, 1.85), (self.LIP_X - 0.05, 6, 6))]   # the catch's mating edge sits here
        return (-10.0, -5.0, -4.0), (self.TIP, 5.0, 1.8 + self.LIP_H), ko

    constraints_text = (
        "- Keep the screw hole, the flat back face and the hook's vertical catch face exactly as they are.\n"
        "- Stay inside the original's bounding box.\n"
        "- Keep the space under the long thin beam clear (another part moves there), and keep the beam no "
        "thicker than 1.85 mm over the 6 mm before the catch face.")


# ---------------------------------------------------------------------------------------------- 10
class TeePlate(GenPart):
    """T-shaped joining plate for aluminium extrusions: the bar's four holes are on one extrusion, the
    stem's two on a crossing one that is pushed sideways."""
    part_id = "tee_plate"
    weak_params = {"t": 3.0, "r": 0.0}
    strong_params = {"t": 4.5, "r": 12.0}
    thickness_params = ("t",)
    crack_normal_hint = None
    HR, BASE_MAX = 2.6, 5.0
    BAR = [(-35, 10), (-20, 10), (20, 10), (35, 10)]
    STEM = [(0, -20), (0, -35)]
    FORCE_N = 300.0
    frame_note = "the extrusions' faces are the plane Z=0 with the plate on +Z"

    def build(self, t, r):
        pts = [(-45, 0), (-10, 0), (-10, -45), (10, -45), (10, 0), (45, 0), (45, 20), (-45, 20)]
        body = xy_prism(pts, 0, t)
        if r > 0:
            body = _fillet_z_edges_near(body, [(-10, 0), (10, 0)], r)
        for x, y in self.BAR + self.STEM:
            body = body.cut(cyl(self.HR, (x, y, -1), (x, y, t + 1)))
        return body

    @property
    def interface_specs(self):
        return ([hole(f"bar_hole_{i}", (x, y, 0), UP, self.HR) for i, (x, y) in enumerate(self.BAR)]
                + [hole(f"stem_hole_{i}", (x, y, 0), UP, self.HR) for i, (x, y) in enumerate(self.STEM)]
                + [plane("underside", (0, 0, 0), UP)])

    def loads(self):
        fixed = [cyl_region((x, y, 1.5), UP, self.HR, 2.5) for x, y in self.BAR]
        load = [cyl_region((x, y, 1.5), UP, self.HR, 2.5) for x, y in self.STEM]
        f = self.FORCE_N * _unit([1.0, -0.15, 0.0])
        under = [(box_region((-46, -46, -0.3), (46, 21, 0.3)), 2)]
        return fixed, load, f, under, []

    def limits(self):
        top = 8.0
        ko = [cyl_region((x, y, (self.BASE_MAX + 0.05 + top) / 2), UP, 5.0, (top - self.BASE_MAX - 0.05) / 2) for x, y in self.BAR + self.STEM]
        return (-45.0, -45.0, 0.0), (45.0, 20.0, top), ko

    constraints_text = (
        "- Keep all six holes and the flat underside exactly as they are.\n"
        "- Stay inside the original's outline, and no more than 8 mm thick.\n"
        "- At most 5 mm thick within 5 mm of any hole, nothing above that there (bolt heads).")


GEN10 = [ClevisBracket, MotorMount, PipeSaddle, Bellcrank, LiftingLug, HingeLeaf, BarClampArm, ShaftCoupler,
         SnapHook, TeePlate]
