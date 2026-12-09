"""Pillow block: a bearing pedestal bolted to a table, loaded by an angled belt pull.

Mounted frame: the table is the plane Z=0, the part sits on +Z. The shaft runs along Y
through a stepped bore centred at (0, *, HC). The 22 mm seat (y from -10 to -3) holds a
608 bearing; a 16 mm clearance bore continues to y=+10.

Load: a belt wrapped on a pulley on the shaft pulls sideways and down-tilted, about 25 degrees
below the +X horizontal. The weak version has a narrow straight neck with sharp corners at the
base, so it cracks at the root of the neck on the side the belt pulls away from (-X).

Why it is harder than the L-bracket:
- The load direction is not "the obvious one" (straight down would only compress the neck).
  The side of the neck that cracked tells which way the belt pulled.
- The base sits on the table: the side the part rocks toward presses into it.
- Bolt length caps the base thickness, and bolt-head clearance stops material near the holes,
  so uniformly thickening the part cannot reach the target.
"""

from __future__ import annotations

import math

import cadquery as cq

from ..interfaces import find_hole_faces, find_planar_faces
from ..spec import Constraints, LoadCase, Material, Region, TaskSpec, rotate_force
from ._common import box, cyl, xz_prism
from .base import PartDefinition

BX, BY = 36.0, 12.0          # base half-extents (72 x 24)
HOLE_X, HOLE_R = 27.0, 3.3   # 2x M6 clearance holes
HC, RO, YR = 32.0, 15.0, 10.0  # bore centre height, housing outer radius, housing half-width
SEAT_R, SEAT_Y0, SEAT_Y1 = 11.0, -10.0, -3.0  # 22 mm bearing seat
CLEAR_R = 8.0                 # 16 mm through bore
FORCE_N = 480.0
PULL_DEG = 25.0               # below +X horizontal
BASE_MAX = 6.0                # bolt length: base no thicker than this near the holes


class PillowBlock(PartDefinition):
    part_id = "pillow_block"
    weak_params = {"tb": 5.0, "wp": 8.0, "wb": 8.0, "ro": RO, "fillet": 0.0}
    strong_params = {"tb": 6.0, "wp": 9.0, "wb": 18.0, "ro": 15.5, "fillet": 3.0}
    thickness_params = ("tb", "wp", "wb")
    crack_normal_hint = (0.0, 0.0, 1.0)  # across the neck

    def build(self, tb: float, wp: float, wb: float, ro: float, fillet: float) -> cq.Workplane:
        base = box((-BX, -BY, 0), (BX, BY, tb))
        # Pedestal: trapezoid from wb wide at the base to wp wide where it meets the housing.
        top = HC - 0.5 * ro
        ped = xz_prism([(-wb / 2, tb - 0.01), (wb / 2, tb - 0.01), (wp / 2, top), (wp / 2, HC),
                        (-wp / 2, HC), (-wp / 2, top)], -YR, YR)
        ring = cyl(ro, (0, -YR, HC), (0, YR, HC))
        body = base.union(ped).union(ring)
        if fillet > 0:
            # Round the two edges where the pedestal meets the top of the base.
            body = body.edges("|Y").edges(cq.selectors.BoxSelector((-wb / 2 - 1, -YR - 1, tb - 0.5),
                                                                  (wb / 2 + 1, YR + 1, tb + 0.5))).fillet(fillet)
        body = body.cut(cyl(SEAT_R, (0, SEAT_Y0 - 1, HC), (0, SEAT_Y1, HC)))
        body = body.cut(cyl(CLEAR_R, (0, SEAT_Y1 - 0.01, HC), (0, YR + 1, HC)))
        for x in (-HOLE_X, HOLE_X):
            body = body.cut(cyl(HOLE_R, (x, 0, -1), (x, 0, 20)))
        return body

    def interface_faces(self, solid):
        return {
            "bolt_hole_left": find_hole_faces(solid, (-HOLE_X, 0, 0), (0, 0, 1), HOLE_R),
            "bolt_hole_right": find_hole_faces(solid, (HOLE_X, 0, 0), (0, 0, 1), HOLE_R),
            "bearing_seat": find_hole_faces(solid, (0, 0, HC), (0, 1, 0), SEAT_R),
            "seat_shoulder": find_planar_faces(solid, (0, 1, 0), (0, SEAT_Y1, 0)),
            "shaft_bore": find_hole_faces(solid, (0, 0, HC), (0, 1, 0), CLEAR_R),
            "base_face": find_planar_faces(solid, (0, 0, 1), (0, 0, 0)),
        }

    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        fixed = [Region.cylinder((x, 0, 3.0), (0, 0, 1), HOLE_R, half_length=4.0) for x in (-HOLE_X, HOLE_X)]
        load = [Region.cylinder((0, (SEAT_Y0 + SEAT_Y1) / 2, HC), (0, 1, 0), SEAT_R, half_length=3.4)]
        table = [(Region.box((-BX - 1, -BY - 1, -0.3), (BX + 1, BY + 1, 0.3)), 2)]
        a = math.radians(PULL_DEG)
        f = [FORCE_N * math.cos(a), 0.0, -FORCE_N * math.sin(a)]
        cases = [
            LoadCase("belt_pull", fixed, load, f, rollers=table),
            LoadCase("hidden_steeper", fixed, load, rotate_force(f, (0, 1, 0), 15), hidden=True, rollers=table),
            LoadCase("hidden_flatter", fixed, load, rotate_force(f, (0, 1, 0), -15), hidden=True, rollers=table),
            LoadCase("hidden_skew", fixed, load, rotate_force(f, (0, 0, 1), 15), hidden=True, rollers=table),
        ]
        head_r = 7.0
        top = HC + RO + 2.0
        cons = Constraints(
            envelope_lo=[-BX, -BY, 0.0],
            envelope_hi=[BX, BY, top],
            keepouts=[
                # bolt heads and the wrench need a clear column above each hole
                *[Region.cylinder((x, 0, (BASE_MAX + 0.05 + top) / 2), (0, 0, 1), head_r, half_length=(top - BASE_MAX - 0.05) / 2)
                  for x in (-HOLE_X, HOLE_X)],
                # bearing goes in from the seat side; the shaft passes out the other side
                Region.cylinder((0, -BY - 3.0, HC), (0, 1, 0), SEAT_R + 0.5, half_length=3.0 + (BY - YR) - 0.2),
                Region.cylinder((0, BY + 3.0, HC), (0, 1, 0), CLEAR_R + 1.0, half_length=3.0 + (BY - YR) - 0.2),
            ],
            mass_cap_g=round(1.1 * strong_mass_g, 2),
        )
        return TaskSpec(
            part_id=self.part_id,
            context_minimal=(
                "A 3D-printed (PLA) part from a small machine. It broke in service. Nothing is recorded about "
                "how it was mounted or what loaded it."
            ),
            constraints_text=(
                "- Keep every hole and bore exactly as it is (same diameter, position and depth), including the "
                "step inside the large bore, and keep the large flat underside flat and in place.\n"
                "- Stay inside the original's bounding box, except that the part may grow upward by up to 2 mm "
                "beyond its original top.\n"
                f"- The flange the two small holes pass through may be at most {BASE_MAX:.0f} mm thick within "
                f"{head_r:.0f} mm of either hole's axis, and nothing may sit above that level there (fastener "
                "heads and tools need the space).\n"
                "- Keep the space in line with the large bore clear, on both sides of the part, out to the "
                "original's bounding box.\n"
                f"- Mass at most {cons.mass_cap_g} g."
            ),
            context=(
                "A 3D-printed (PLA) pillow block. It is bolted to a flat table with two M6 bolts through the "
                "6.6 mm holes, its underside resting on the table. A 608 bearing sits in the 22 mm seat; the "
                "shaft carries a pulley whose belt runs sideways and down to a motor. The block cracked."
            ),
            load_description=(
                f"Belt pull of {FORCE_N:.0f} N on the bearing, {PULL_DEG:.0f} degrees below horizontal, "
                "perpendicular to the shaft. The bolts hold the flange; the underside rests on the table."
            ),
            material=Material(),
            constraints=cons,
            load_cases=cases,
            fea_mesh_size=1.6,
            fea_exclusion=2.5,
        )
