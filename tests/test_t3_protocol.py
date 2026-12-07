"""T3 must reuse only the accepted same-seed evidence and preserve the fixed protocol."""

import copy
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/t3_protocol.py"
_SPEC = importlib.util.spec_from_file_location("t3_protocol_tests", _SCRIPT)
protocol = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(protocol)


@pytest.fixture(scope="module")
def manifest():
    return protocol.build_training_manifest()


def test_real_inventory_has_exact_authorized_tasks_seeds_and_inherited_budgets(manifest):
    rows = manifest["runs"]
    assert len(rows) == len({row["cell_id"] for row in rows}) == 15
    assert len([row for row in rows if row["reused_training"]]) == 2
    assert len([row for row in rows if not row["reused_training"]]) == 13
    expected = {
        (task, model, seed)
        for task, models in {
            "BlockRotateZ": ("palm_star", "thumb_star", "full_graph"),
            "EggRotate": ("palm_star", "thumb_star"),
        }.items()
        for model in models
        for seed in (42, 43, 44)
    }
    assert {(row["task"], row["model"], row["seed"]) for row in rows} == expected
    teachers = {(row["task"], row["seed"]): row for row in manifest["teachers"]}
    assert len(teachers) == 6
    for row in rows:
        teacher = teachers[row["task"], row["seed"]]
        assert row["teacher_checkpoint"] == teacher["checkpoint"]
        assert row["teacher_sha256"] == teacher["checkpoint_sha256"]
        assert teacher["steps"] == 1_000_000
        assert not row["run_name"].startswith("t2_") or row["reused_training"]
    assert sum(row["new_training_steps_planned"] for row in rows) == 13_000_000
    assert manifest["planned_budget"]["reused_student_training_steps"] == 2_000_000
    assert manifest["planned_budget"]["unique_reused_teacher_training_steps"] == 6_000_000


def test_real_t2_reuse_keeps_original_identity_and_rejects_cross_seed_or_hash(manifest):
    reused = [row for row in manifest["runs"] if row["reused_training"]]
    assert {row["run_name"] for row in reused} == {
        "t2_block_mst_distill_s42",
        "t2_block_thumb_distill_s42",
    }
    for original in reused:
        assert original["status"] == "complete"
        assert original["steps"] == 1_000_000 and original["updates"] == 123_800
        assert original["post_annealing_validation_points"] == 21
        wrong_seed = copy.deepcopy(original)
        wrong_seed["seed"] = 43
        with pytest.raises(ValueError, match="arguments"):
            protocol.validate_student(wrong_seed, manifest["protocol"])
        wrong_hash = copy.deepcopy(original)
        wrong_hash["checkpoint_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="replaced"):
            protocol.validate_student(wrong_hash, manifest["protocol"])
        wrong_teacher = copy.deepcopy(original)
        wrong_teacher["teacher_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="Teacher identity"):
            protocol.validate_student(wrong_teacher, manifest["protocol"])


def test_incomplete_student_is_not_promoted_to_complete(manifest, tmp_path):
    row = copy.deepcopy(next(row for row in manifest["runs"] if not row["reused_training"]))
    row["log"] = str(tmp_path / "t3_incomplete.jsonl")
    assert protocol.validate_student(row, manifest["protocol"]) is False
    Path(row["log"]).write_text('{"event":"config"}\n')
    assert protocol.validate_student(row, manifest["protocol"]) is False
    assert row["status"] == "pending"
