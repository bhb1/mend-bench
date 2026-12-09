"""L-bracket: wall-mounted, load hangs from a hole at the tip of the horizontal leg.

Mounted frame: the wall is the plane X=0, the part sits on +X, Z is up,
Y is across the bracket width. The weak version has a sharp inside corner and
thin plates, so it cracks at the inside corner. The strong version adds a
fillet, thicker plates and a central gusset.
"""

from __future__ import annotations

import cadquery as cq

from ..interfaces import find_hole_faces, find_planar_faces
from ..spec import Constraints, LoadCase, Material, Region, TaskSpec, rotate_force
from .base import PartDefinition

W = 30.0  # width (Y)
H = 40.0  # vertical leg height (Z)
L = 50.0  # horizontal leg length (X)
MOUNT_Y, MOUNT_Z, MOUNT_R = 8.0, 28.0, 2.75  # 2x M5 clearance holes through the vertical leg
LOAD_X, LOAD_R = 40.0, 4.0  # 8 mm hole the load hangs from
FORCE_N = 75.0  # weak: SF ~0.8 (cracks at inside corner); strong: SF ~2.3


class LBracket(PartDefinition):
    part_id = "l_bracket"
    weak_params = {"t": 3.0, "fillet": 0.0, "gusset_t": 0.0, "gusset_size": 0.0}
    strong_params = {"t": 4.0, "fillet": 6.0, "gusset_t": 3.0, "gusset_size": 22.0}
    thickness_params = ("t",)

    def build(self, t: float, fillet: float, gusset_t: float, gusset_size: float) -> cq.Workplane:
        prof = [(0, 0), (L, 0), (L, t), (t, t), (t, H), (0, H)]
        # "XZ" workplane: local x -> global X, local y -> global Z; extrude along -Y, `both` makes it symmetric.
        body = cq.Workplane("XZ").polyline(prof).close().extrude(W / 2, both=True)
        if fillet > 0:
            body = body.edges("|Y").edges(cq.selectors.NearestToPointSelector((t, 0, t))).fillet(fillet)
        if gusset_t > 0 and gusset_size > 0:
            tri = [(t, t), (t + gusset_size, t), (t, t + gusset_size)]
            g = cq.Workplane("XZ").polyline(tri).close().extrude(gusset_t / 2, both=True)
            body = body.union(g)
        cut_len = 4 * H
        for y in (-MOUNT_Y, MOUNT_Y):
            body = body.cut(cq.Workplane().add(cq.Solid.makeCylinder(MOUNT_R, cut_len, cq.Vector(-cut_len / 2, y, MOUNT_Z), cq.Vector(1, 0, 0))))
        body = body.cut(cq.Workplane().add(cq.Solid.makeCylinder(LOAD_R, cut_len, cq.Vector(LOAD_X, 0, -cut_len / 2), cq.Vector(0, 0, 1))))
        return body

    def interface_faces(self, solid):
        return {
            "mount_hole_left": find_hole_faces(solid, (0, -MOUNT_Y, MOUNT_Z), (1, 0, 0), MOUNT_R),
            "mount_hole_right": find_hole_faces(solid, (0, MOUNT_Y, MOUNT_Z), (1, 0, 0), MOUNT_R),
            "load_hole": find_hole_faces(solid, (LOAD_X, 0, 0), (0, 0, 1), LOAD_R),
            "wall_face": find_planar_faces(solid, (1, 0, 0), (0, 0, 0)),
        }

    def task_spec(self, strong_mass_g: float) -> TaskSpec:
        fixed = [Region.cylinder((0, y, MOUNT_Z), (1, 0, 0), MOUNT_R, half_length=8.0) for y in (-MOUNT_Y, MOUNT_Y)]
        load = [Region.cylinder((LOAD_X, 0, 3.0), (0, 0, 1), LOAD_R, half_length=6.0)]
        # The bottom of the vertical leg bears against the wall (pushes into it under this load).
        wall = [(Region.box((-0.3, -W, -1.0), (0.3, W, 20.0)), 0)]
        f = [0.0, 0.0, -FORCE_N]
        cases = [
            LoadCase("hang_down", fixed, load, f, rollers=wall),
            LoadCase("hidden_side_tilt", fixed, load, rotate_force(f, (1, 0, 0), 15), hidden=True, rollers=wall),
            LoadCase("hidden_pull_tilt", fixed, load, rotate_force(f, (0, 1, 0), -15), hidden=True, rollers=wall),
        ]
        # One uniform rule for every hole (so the rules don't reveal which hole carries the load):
        # within 6 mm of a hole's axis, material may extend at most 6 mm from the outer face of the leg.
        clear_r, max_t = 6.0, 6.0
        cons = Constraints(
            envelope_lo=[0.0, -W / 2, 0.0],
            envelope_hi=[L + 2.0, W / 2, H + 5.0],
            keepouts=[
                Region.cylinder((max_t + 7.0, y, MOUNT_Z), (1, 0, 0), clear_r, half_length=7.0) for y in (-MOUNT_Y, MOUNT_Y)
            ] + [Region.cylinder((LOAD_X, 0, (max_t + H + 5.0) / 2), (0, 0, 1), clear_r, half_length=(H + 5.0 - max_t) / 2)],
            mass_cap_g=round(1.2 * strong_mass_g, 2),
        )
        mass_cap = cons.mass_cap_g
        return TaskSpec(
            part_id=self.part_id,
            context_minimal=(
                "A 3D-printed (PLA) L-shaped bracket. It cracked in service. Nothing is recorded about how "
                "it was mounted or what it carried."
            ),
            constraints_text=(
                "- Keep every hole exactly as it is (same diameter, same position), and keep the two outer faces "
                "of the L (the faces on the outside of the corner) flat and in place.\n"
                "- No material outside the L: nothing beyond the outer face of either leg.\n"
                "- No wider than the original. The 50 mm leg may grow by at most 2 mm and the 40 mm leg by at "
                "most 5 mm.\n"
                f"- Within {clear_r:.0f} mm of any hole's axis, material may extend at most {max_t:.0f} mm from the "
                "outer face of the leg the hole passes through. Fasteners and fittings need that space.\n"
                f"- Mass at most {mass_cap} g."
            ),
            context=(
                "A 3D-printed (PLA) L-shaped wall bracket. The vertical leg is bolted flat against a wall "
                "with two M5 bolts through the two 5.5 mm holes. A load hangs from a hook through the "
                "8 mm hole near the tip of the horizontal leg. The bracket cracked in service."
            ),
            load_description=(
                f"{FORCE_N:.0f} N straight down (toward the floor), applied through the 8 mm hole. "
                "The two 5.5 mm holes are fixed (bolted to a vertical wall)."
            ),
            material=Material(),
            constraints=cons,
            load_cases=cases,
            fea_mesh_size=1.6,
            fea_exclusion=2.5,
        )
