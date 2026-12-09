"""Registry of benchmark parts. Add a new part by subclassing PartDefinition and listing it here."""

from . import step_part
from .base import PartDefinition
from .crank_arm import CrankArm
from .l_bracket import LBracket
from .pillow_block import PillowBlock
from .wall_hook import WallHook
from .gen10 import GEN10

PARTS: dict[str, type[PartDefinition]] = {
    LBracket.part_id: LBracket,
    PillowBlock.part_id: PillowBlock,
    CrankArm.part_id: CrankArm,
    WallHook.part_id: WallHook,
    **{c.part_id: c for c in GEN10},
}


def get_part(part_id: str) -> PartDefinition:
    """Generated parts (PARTS) and STEP-defined parts (Parts/*.json, see step_part.py)."""
    if part_id in PARTS:
        return PARTS[part_id]()
    step = step_part.discover()
    if part_id in step:
        return step_part.StepPart(step[part_id])
    raise KeyError(f"unknown part '{part_id}'. Known: {sorted(PARTS) + sorted(step)}")


def all_part_ids() -> list[str]:
    return sorted(PARTS) + sorted(step_part.discover())
