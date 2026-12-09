"""End-to-end checks: build a task, then confirm the verifier rewards right answers and penalizes wrong ones.

Slow (FEA + meshing): about 6-8 minutes. Run with:  .venv/bin/pytest -q tests
"""

import json

import cadquery as cq
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mendcad.baselines import run_baseline
from mendcad.geometry import export_step, transform_shape
from mendcad.parts import get_part
from mendcad.parts import l_bracket as lb
from mendcad.task_builder import build_task
from mendcad.verifier import GroundTruth, score_reinforce, score_restore, verify


@pytest.fixture(scope="session")
def task(tmp_path_factory):
    return build_task("l_bracket", tmp_path_factory.mktemp("tasks"), "synthetic", seed=0, load_info="infer",
                      log=lambda *a: None)


@pytest.fixture(scope="session")
def gt(task):
    return GroundTruth(task / "tests" / "hidden")


def test_task_layout_hides_ground_truth(task):
    env = task / "environment"
    assert (task / "instruction.md").exists() and (task / "task.toml").exists()
    assert len(list((env / "inputs" / "scan").glob("*.ply"))) >= 2
    leaked = [p for p in env.rglob("*") if p.name in {"weak.step", "strong.step", "reference.json", "interfaces.json"}
              or "parts" in p.parts or p.name == "verifier.py"]
    assert not leaked, f"ground truth leaked into agent environment: {leaked}"


def test_infer_mode_reveals_no_load_information(task):
    inputs = task / "environment" / "inputs"
    assert not (inputs / "load.json").exists() and not (inputs / "constraints.json").exists()
    text = (task / "instruction.md").read_text() + "".join(p.read_text() for p in inputs.glob("*.md"))
    for leak in ["wall", "hang", "hook", "bolted", "75 N", "straight down", "28.0", "40.0"]:
        assert leak not in text, f"instruction leaks load information: {leak!r}"
    assert "loads.json" in (task / "instruction.md").read_text()


def test_oracle_scores_near_one(task, tmp_path):
    out = run_baseline("oracle", task / "tests" / "hidden", tmp_path, log=lambda *a: None)
    r = verify(task / "tests" / "hidden", out)
    assert r["restore"]["score"] > 0.98
    assert r["reinforce"]["score"] > 0.98
    assert r["reinforce"]["survives_all_loads"]
    assert r["load_inference"]["score"] > 0.95


def test_unreinforced_part_scores_low(task, tmp_path):
    out = run_baseline("no_reinforce", task / "tests" / "hidden", tmp_path, log=lambda *a: None)
    r = verify(task / "tests" / "hidden", out)
    assert r["reinforce"]["score"] < 0.5
    assert not r["reinforce"]["survives_all_loads"]


def test_random_pose_is_registered(gt, tmp_path):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [37, -122, 64], degrees=True).as_matrix()
    T[:3, 3] = [120, -40, 7]
    export_step(transform_shape(get_part("l_bracket").weak(), T), tmp_path / "restored.step")
    rep, _ = score_restore(gt, tmp_path / "restored.step")
    assert rep["iou"] > 0.98 and rep["interfaces"]["all_ok"]


def test_shifted_hole_fails_interface(gt, tmp_path):
    p = get_part("l_bracket")
    orig = lb.LOAD_X
    try:
        lb.LOAD_X = orig + 1.5  # load hole 1.5 mm off
        export_step(p.weak(), tmp_path / "restored.step")
    finally:
        lb.LOAD_X = orig
    rep, _ = score_restore(gt, tmp_path / "restored.step")
    assert not rep["interfaces"]["per_interface"]["load_hole"]["ok"]
    assert rep["interfaces"]["per_interface"]["mount_hole_left"]["ok"]


def test_keepout_violation_zeroes_reinforce(gt, tmp_path):
    p = get_part("l_bracket")
    # Post on the plate within the 6 mm clearance ring around the 8 mm hole (clear of the hole itself).
    post = cq.Workplane().box(1.0, 0.8, 10).translate((40.0, -5.0, 8.5))
    bad = p.build(**p.strong_params).union(post).val()
    export_step(bad, tmp_path / "reinforced.step")
    rep = score_reinforce(gt, tmp_path / "reinforced.step", None)
    assert rep["score"] == 0.0 and not rep["gates"]["keepouts_ok"]


def test_missing_outputs_score_zero(task, tmp_path):
    r = verify(task / "tests" / "hidden", tmp_path)
    assert r["mendscore"] == 0.0 and r["restore"]["valid"] is False


def _write_loads(path, fixed, load, force, rollers=()):
    path.write_text(json.dumps({"load_cases": [{"name": "guess", "fixed": fixed, "load": load, "force": force,
                                                "rollers": list(rollers)}]}))


def test_inferred_loads_scored(gt, tmp_path):
    """True loads posed into a random frame score high; a plausible-but-wrong guess scores low."""
    T = np.eye(4)
    # A 90-degree pose: the wall normal stays on an axis, so the wall contact can be stated as a roller.
    T[:3, :3] = Rotation.from_euler("xyz", [0, 90, 90], degrees=True).as_matrix()
    T[:3, 3] = [-30, 12, 55]
    part = get_part("l_bracket")
    export_step(transform_shape(part.weak(), T), tmp_path / "restored.step")
    _, T_restored = score_restore(gt, tmp_path / "restored.step")  # maps posed restored -> ground truth
    Tinv = np.linalg.inv(T_restored)
    R, t = Tinv[:3, :3], Tinv[:3, 3]
    pose = lambda c: (R @ np.asarray(c, float) + t).tolist()  # noqa: E731
    holes = [{"kind": "cylinder", "center": pose((0, y, lb.MOUNT_Z)), "axis": (R @ [1, 0, 0]).tolist(),
              "radius": lb.MOUNT_R, "half_length": 8} for y in (-lb.MOUNT_Y, lb.MOUNT_Y)]
    load_hole = [{"kind": "cylinder", "center": pose((lb.LOAD_X, 0, 1.5)), "axis": (R @ [0, 0, 1]).tolist(),
                  "radius": lb.LOAD_R, "half_length": 6}]
    from mendcad.verifier import score_loads
    wall_axis = int(np.argmax(np.abs(R @ [1, 0, 0])))
    corners = np.array([pose((x, y, z)) for x in (-0.3, 0.3) for y in (-lb.W, lb.W) for z in (-1.0, 20.0)])
    wall = [[{"kind": "box", "lo": corners.min(0).tolist(), "hi": corners.max(0).tolist()}, wall_axis]]
    good = tmp_path / "good.json"
    _write_loads(good, holes, load_hole, (R @ [0, 0, -100]).tolist(), wall)
    g = score_loads(gt, good, T_restored)
    assert g["score"] > 0.9, g
    # Wrong: clamped at the 8 mm hole, pulled sideways at the bolt holes.
    bad = tmp_path / "bad.json"
    _write_loads(bad, load_hole, holes, (R @ [0, 100, 0]).tolist())
    b = score_loads(gt, bad, T_restored)
    assert b["score"] < 0.4, b


# ----------------------------------------------------------------------------- every part (fast checks)
from mendcad.geometry import check_validity, mass_g  # noqa: E402
from mendcad.parts import all_part_ids  # noqa: E402

LEAK_WORDS = {
    "pillow_block": ["belt", "pulley", "bearing", "table", "bolted", "480", "pillow"],
    "crank_arm": ["crank", "clevis", "link", "tangential", "drive", "115", "torque"],
    "wall_hook": ["wall", "hang", "hook", "bag", "screwed", "225", "cradle"],
    "l_bracket": ["wall", "hang", "hook", "bolted", "75 N", "straight down"],
    "phys_bracket": ["wall", "shelf", "250", "down"],
    "phys_hook": ["wall", "hang", "weight", "100 n"],
    "phys_flange": ["shaft", "sideways", "2800", "radial"],
    "phys_arm": ["crank", "pedal", "handle", "190", "hub"],
    "phys_coupling": ["bent", "pull", "1550", "elbow"],
    "clevis_bracket": ["pin", "clevis", "pull", "sling"],
    "motor_mount": ["motor", "torque", "pulley", "belt", "weight"],
    "pipe_saddle": ["pipe", "water", "hammer", "clamp"],
    "bellcrank": ["bellcrank", "link", "pivot", "push"],
    "lifting_lug": ["lift", "sling", "shackle", "crane", "hoist"],
    "hinge_leaf": ["hinge", "door", "knuckle", "leaf"],
    "bar_clamp_arm": ["handlebar", "bike", "phone", "brak", "device"],
    "shaft_coupler": ["torque", "coupl", "drive", "hex key"],
    "snap_hook": ["snap", "flex", "ramp", "insert"],
    "tee_plate": ["extrusion", "sideways", "shear"],
}


@pytest.mark.parametrize("pid", all_part_ids())
def test_part_is_well_formed(pid):
    part = get_part(pid)
    weak, strong = part.weak(), part.strong()
    for shape in (weak, strong):
        assert check_validity(shape).ok
    for name, faces in part.interface_faces(weak).items():
        assert faces, f"{pid}: interface {name} not found on weak part"
        assert part.interface_faces(strong)[name], f"{pid}: interface {name} lost on strong part"
    spec = part.task_spec(mass_g(strong, 1.24e-3))
    assert spec.constraints.mass_cap_g > mass_g(strong, 1.24e-3)
    text = (spec.context_minimal + spec.constraints_text).lower()
    for w in LEAK_WORDS[pid]:
        assert w.lower() not in text, f"{pid}: infer-mode text leaks {w!r}"


def test_lever_loads_balance_and_round_trip(tmp_path):
    """A shaft lever: bore forces balance the hand force and its moment, and survive spec serialization."""
    from mendcad.parts.step_part import lever_bore_forces
    from mendcad.spec import TaskSpec, load_cases_from_dict
    from dataclasses import asdict
    f_far, f_near = lever_bore_forces(height=200, far=35, near=3, hand_force=100)
    assert abs(f_far - f_near - 100) < 1e-9                       # forces balance
    assert abs(f_far * (35 - 3) - 100 * (200 - 3)) < 1e-6         # moments about the near zone balance
    spec = get_part("phys_flange").task_spec(36.0)
    assert spec.load_cases[0].extra_loads, "lever should add the near-zone load"
    spec.to_json(tmp_path / "spec.json")
    back = TaskSpec.from_json(tmp_path / "spec.json")
    assert np.allclose(back.load_cases[0].extra_loads[0][1], spec.load_cases[0].extra_loads[0][1])
    lc = load_cases_from_dict({"load_cases": [asdict(spec.load_cases[0])]})[0]   # oracle's loads.json format
    assert np.allclose(lc.extra_loads[0][1], spec.load_cases[0].extra_loads[0][1])
