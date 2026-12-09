"""Crank arm: a hub clamped on a D-shaft, a tapered arm, and a post with a cross-pin at the tip.

Mounted frame: the shaft axis is Z through the origin; the hub occupies z 0..HH. The arm runs
along +X in z 0..ta. At x=L a post rises to z=HP; a 5 mm pin hole crosses it along X at z=ZP,
where a clevis link attaches.

Load: the link pulls tangentially (+Y) on the pin, driving the shaft. Because the pin sits ZP above
the arm, the arm is bent sideways (in its own plane) *and* twisted. The weak arm is thin and meets
the hub with a sharp corner, so it cracks at the hub; the twist tilts the crack surface.

Why it is harder:
- The pin could plausibly carry a push/pull along the arm, a vertical load, or a tangential one.
  Only the tangential pull cracks the arm where it broke, with that tilt; the tilt also gives the sign.
- The clevis needs room around the pin, and the arm must stay low (it swings under other parts),
  so the obvious "make it thicker" fix is capped.
"""

from __future__ import annotations

import cadquery as cq
import shapely.geometry as sg

from ..interfaces import find_hole_faces, find_planar_faces
from ..spec import Constraints, LoadCase, Material, Region, TaskSpec, rotate_force
from ._common import box, cyl, xy_prism
from .base import PartDefinition

RH, HH = 11.0, 14.0           # hub radius and height
BORE_R, FLAT_X = 4.0, -3.5    # 8 mm D-bore, flat at x=-3.5
SET_R, SET_Z = 1.25, 7.0      # M3 set-screw hole (tapped size), along X into the flat
L = 60.0                      # hub axis to post axis
RP, HP = 6.0, 24.0            # post radius and height
PIN_R, ZP = 2.5, 18.0         # 5 mm cross-pin hole along X
ARM_MAX = 8.0                 # the arm must stay below this height between hub and post
FORCE_N = 115.0


class CrankArm(PartDefinition):
    part_id = "crank_arm"
    weak_params = {"ta": 5.0, "wh": 14.0, "we": 10.0, "root_r": 0.0, "post_base": 0.0}
    strong_params = {"ta": 8.0, "wh": 20.0, "we": 12.0, "root_r": 6.0, "post_base": 7.5}
    thickness_params = ("ta",)

    def build(self, ta: float, wh: float, we: float, root_r: float, post_base: float) -> cq.Workplane:
        hub = cyl(RH, (0, 0, 0), (0, 0, HH))
        outline = sg.Point(0, 0).buffer(RH, 64).union(sg.Polygon([(0, -wh / 2), (L, -we / 2), (L, we / 2), (0, wh / 2)]))
        if root_r > 0:  # round the concave corners where the arm meets the hub (morphological closing)
            outline = outline.buffer(root_r, 32).buffer(-root_r, 32)
        arm = xy_prism(list(outline.exterior.coords)[:-1], 0, ta)
        post = cyl(RP, (L, 0, 0), (L, 0, HP))
        body = hub.union(arm).union(post)
        if post_base > 0:  # flared foot where the post meets the arm (stays below ARM_MAX)
            body = body.union(cq.Workplane().add(cq.Solid.makeCone(post_base, RP, ARM_MAX - 0.5, cq.Vector(L, 0, 0),
                                                                    cq.Vector(0, 0, 1))))
        # D-bore: circle minus the flat side
        bore = cyl(BORE_R, (0, 0, -1), (0, 0, HH + 1)).cut(box((-BORE_R - 1, -BORE_R - 1, -2), (FLAT_X, BORE_R + 1, HH + 2)))
        body = body.cut(bore)
        body = body.cut(cyl(SET_R, (-RH - 1, 0, SET_Z), (FLAT_X + 0.01, 0, SET_Z)))
        body = body.cut(cyl(PIN_R, (L - RP - 2, 0, ZP), (L + RP + 2, 0, ZP)))
        return body

    def interface_faces(self, solid):
        return {
            "d_bore": find_hole_faces(solid, (0, 0, 0), (0, 0, 1), BORE_R),
            "d_flat": find_planar_faces(solid, (1, 0, 0), (FLAT_X, 0, 0)),
            "set_screw": find_hole_faces(solid, (0, 0, SET_Z), (1, 0, 0), SET_R),
            "pin_hole": find_hole_faces(solid, (L, 0, ZP), (1, 0, 0), PIN_R),
        }

    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        fixed = [Region.cylinder((0, 0, HH / 2), (0, 0, 1), BORE_R, half_length=HH / 2 + 1),
                 Region.box((FLAT_X - 0.4, -3.0, -1.0), (FLAT_X + 0.4, 3.0, HH + 1))]
        load = [Region.cylinder((L, 0, ZP), (1, 0, 0), PIN_R, half_length=RP + 1)]
        f = [0.0, FORCE_N, 0.0]
        cases = [
            LoadCase("link_pull", fixed, load, f),
            LoadCase("hidden_up", fixed, load, rotate_force(f, (1, 0, 0), 15), hidden=True),
            LoadCase("hidden_down", fixed, load, rotate_force(f, (1, 0, 0), -15), hidden=True),
            LoadCase("hidden_along", fixed, load, rotate_force(f, (0, 0, 1), 15), hidden=True),
        ]
        top = HP + 1.0
        clev_r = 8.0
        cons = Constraints(
            envelope_lo=[-RH, -12.0, 0.0],
            envelope_hi=[L + RP + 2.0, 12.0, top],
            keepouts=[
                # the arm swings under other parts: nothing above ARM_MAX between hub and post
                Region.box((RH + 1.0, -13.0, ARM_MAX + 0.05), (L - RP - 1.0, 13.0, top + 1)),
                # clevis cheeks on both sides of the post, around the pin
                Region.cylinder((L + RP + 0.2 + 4.0, 0, ZP), (1, 0, 0), clev_r, half_length=4.0),
                Region.cylinder((L - RP - 0.2 - 4.0, 0, ZP), (1, 0, 0), clev_r, half_length=4.0),
                # the shaft continues above the hub
                Region.cylinder((0, 0, HH + (top - HH) / 2 + 0.1), (0, 0, 1), RH + 0.5, half_length=(top - HH) / 2),
            ],
            mass_cap_g=round(1.1 * strong_mass_g, 2),
        )
        return TaskSpec(
            part_id=self.part_id,
            context_minimal=(
                "A 3D-printed (PLA) part from a small mechanism. It broke in service. Nothing is recorded about "
                "how it was mounted or what loaded it."
            ),
            constraints_text=(
                "- Keep every hole exactly as it is (same shape, diameter and position), including the flat in "
                "the large hole and the small hole that meets that flat.\n"
                "- Stay inside the original's bounding box, except the far end may grow by up to 2 mm.\n"
                f"- Between the round boss and the post, nothing may be more than {ARM_MAX:.0f} mm above the "
                "underside (other parts pass over it).\n"
                "- Nothing may be added above the round boss (the shaft continues there).\n"
                f"- Around the small cross hole in the post: within {clev_r:.0f} mm of its axis, the post may not "
                f"grow along that axis (another part sits there).\n"
                f"- Mass at most {cons.mass_cap_g} g."
            ),
            context=(
                "A 3D-printed (PLA) crank arm. It is clamped on an 8 mm D-shaft through its D-bore, held by a "
                "set screw. A clevis link pins through the 5 mm cross hole in the post and pulls the arm round "
                "to drive the shaft. The arm cracked."
            ),
            load_description=(
                f"{FORCE_N:.0f} N tangential pull on the pin (perpendicular to the arm, in the arm's plane). "
                "The D-bore is held fixed by the shaft."
            ),
            material=Material(),
            constraints=cons,
            load_cases=cases,
            fea_mesh_size=1.4,
            fea_exclusion=2.5,
        )
