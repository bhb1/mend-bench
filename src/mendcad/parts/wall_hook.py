"""Wall hook: a tall backplate screwed to a wall near its top, with a J-hook at the bottom.

Mounted frame: the wall is the plane X=0, the part sits on +X, Z is up, Y across the width.
Two countersunk screws pass through the backplate near its top (z=ZS). The hook leaves the
bottom of the backplate along +X and turns up at the tip; whatever hangs on it sits in the
rounded cradle inside the tip.

Load: a hanging load pulls straight down in the cradle. That moment pivots the part about its
bottom edge, which presses into the wall. With that contact, the bending peaks low down where the
hook meets the backplate, and that is where the weak version cracks. Without the contact the
screws would have to carry the whole moment, and FEA puts the hot spot at the screw holes,
50 mm away from the actual break.

Why it is harder:
- Getting the break location right *requires* modelling the wall contact.
- The cradle and the opening of the hook must stay as they are, and screwdriver access caps the
  backplate's thickness at the screws, so thickening alone cannot reach the target.
"""

from __future__ import annotations

import cadquery as cq

from ..interfaces import find_hole_faces, find_planar_faces
from ..spec import Constraints, LoadCase, Material, Region, TaskSpec, rotate_force
from ._common import box, cyl, xz_prism
from .base import PartDefinition

BW = 15.0                   # backplate half-width at the top (30 mm)
H = 70.0                    # backplate height
Z_NARROW, Z_WIDE = 28.0, 40.0  # the plate widens from the hook width to 2*BW between these heights
SCREW_Y, ZS, SCREW_R = 9.0, 60.0, 2.25  # 2x countersunk 4.5 mm holes
XE, ZT, TT, TA = 40.0, 22.0, 5.0, 6.0   # hook reach, tip top, tip thickness, arm thickness
RC = 5.0                    # cradle radius (inside the tip)
FORCE_N = 225.0
PLATE_MAX = 6.0             # screwdriver access: backplate at most this thick around the screws


class WallHook(PartDefinition):
    part_id = "wall_hook"
    weak_params = {"tb": 4.0, "hw": 8.0, "root_r": 2.0, "gusset": 0.0}
    strong_params = {"tb": 6.0, "hw": 12.0, "root_r": 4.0, "gusset": 9.0}
    thickness_params = ("tb",)

    def build(self, tb: float, hw: float, root_r: float, gusset: float) -> cq.Workplane:
        # backplate outline in (y, z): hook-wide at the bottom, 2*BW wide at the top; extruded 0..tb in X
        outline = [(-hw, 0), (hw, 0), (hw, Z_NARROW), (BW, Z_WIDE), (BW, H), (-BW, H), (-BW, Z_WIDE), (-hw, Z_NARROW)]
        plate = cq.Workplane("YZ").polyline(outline).close().extrude(tb)
        hook = xz_prism([(0, 0), (XE, 0), (XE, ZT), (XE - TT, ZT), (XE - TT, TA), (0, TA)], -hw, hw)
        body = plate.union(hook)
        if gusset > 0:  # triangular fill in the corner between arm and backplate
            body = body.union(xz_prism([(tb - 0.01, TA - 0.01), (tb + gusset, TA - 0.01), (tb - 0.01, TA + gusset)], -hw, hw))
        # cradle: round the inside corner of the tip
        body = body.edges("|Y").edges(cq.selectors.NearestToPointSelector((XE - TT, 0, TA))).fillet(RC)
        body = body.edges("|Y").edges(cq.selectors.NearestToPointSelector((XE, 0, 0))).fillet(3.0)
        if root_r > 0:
            sel = cq.selectors.BoxSelector((tb - 0.2, -hw - 0.1, TA - 0.2), (tb + gusset + 0.2, hw + 0.1, TA + gusset + 0.2))
            body = body.edges("|Y").edges(sel).fillet(root_r)
        for y in (-SCREW_Y, SCREW_Y):
            body = body.cut(cyl(SCREW_R, (-1, y, ZS), (tb + 1, y, ZS)))
            sink = cq.Solid.makeCone(SCREW_R, 2 * SCREW_R + 0.5, SCREW_R + 0.5, cq.Vector(tb - SCREW_R, y, ZS), cq.Vector(1, 0, 0))
            body = body.cut(cq.Workplane().add(sink))
        return body

    def interface_faces(self, solid):
        return {
            "screw_left": find_hole_faces(solid, (0, -SCREW_Y, ZS), (1, 0, 0), SCREW_R),
            "screw_right": find_hole_faces(solid, (0, SCREW_Y, ZS), (1, 0, 0), SCREW_R),
            "wall_face": find_planar_faces(solid, (1, 0, 0), (0, 0, 0)),
            "cradle": find_hole_faces(solid, (XE - TT - RC, 0, TA + RC), (0, 1, 0), RC),
        }

    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        fixed = [Region.cylinder((2.0, y, ZS), (1, 0, 0), SCREW_R, half_length=3.0) for y in (-SCREW_Y, SCREW_Y)]
        load = [Region.box((XE - TT - RC - 4.0, -BW, TA - 0.4), (XE - TT - 0.5, BW, TA + 2.0))]
        wall = [(Region.box((-0.3, -BW - 1, -1.0), (0.3, BW + 1, 15.0)), 0)]
        f = [0.0, 0.0, -FORCE_N]
        cases = [
            LoadCase("hanging", fixed, load, f, rollers=wall),
            LoadCase("hidden_swing_out", fixed, load, rotate_force(f, (0, 1, 0), -15), hidden=True, rollers=wall),
            LoadCase("hidden_swing_side", fixed, load, rotate_force(f, (1, 0, 0), 15), hidden=True, rollers=wall),
        ]
        cons = Constraints(
            envelope_lo=[0.0, -BW, 0.0],  # (the bottom part may widen up to the top's width)
            envelope_hi=[XE + 1.0, BW, H + 2.0],
            keepouts=[
                # the opening of the hook (what hangs there needs the room)
                Region.box((12.0, -BW - 1, 12.0), (XE - TT - 0.2, BW + 1, H + 3.0)),
                # screwdriver access in front of each screw
                *[Region.cylinder((PLATE_MAX + 0.05 + 20.0, y, ZS), (1, 0, 0), 5.0, half_length=20.0) for y in (-SCREW_Y, SCREW_Y)],
            ],
            mass_cap_g=round(1.1 * strong_mass_g, 2),
        )
        return TaskSpec(
            part_id=self.part_id,
            context_minimal=(
                "A 3D-printed (PLA) part. It broke in service. Nothing is recorded about how it was mounted or "
                "what loaded it."
            ),
            constraints_text=(
                "- Keep both small holes exactly as they are (diameter, position, countersink side), keep the "
                "large flat back face flat and in place, and keep the rounded inside corner of the upturned tip "
                "exactly as it is.\n"
                "- Stay inside the original's bounding box, except the top may grow by up to 2 mm and the "
                "far end by up to 1 mm.\n"
                f"- In front of each small hole, nothing more than {PLATE_MAX:.0f} mm from the back face within "
                "5 mm of the hole's axis (tool access).\n"
                "- Keep the opening between the back plate and the upturned tip clear: more than 12 mm from the "
                "back face, more than 12 mm above the underside, and short of the tip, there must be no material.\n"
                f"- Mass at most {cons.mass_cap_g} g."
            ),
            context=(
                "A 3D-printed (PLA) wall hook. Two countersunk screws through the holes near the top hold the "
                "back face against a wall. A bag hangs in the rounded cradle of the hook. The hook broke."
            ),
            load_description=(
                f"{FORCE_N:.0f} N straight down in the cradle. The screws hold the plate; its lower part bears "
                "against the wall."
            ),
            material=Material(),
            constraints=cons,
            load_cases=cases,
            fea_mesh_size=1.4,
            fea_exclusion=2.5,
        )
