"""Paired training-seed statistics and strict archive reuse for the T3 protocol."""

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "t3_evaluation_under_test", SCRIPTS / "t3_evaluate.py"
)
t3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t3)


def outcome(successes, first_seed=t3.FIRST_B4):
    """Synthetic validator fixture, never an experiment artifact."""
    return {
        "first_seed": first_seed,
        "episodes": 100,
        "successes": successes,
        "success_rate": successes / 100,
        "mean_return": -10.0,
        "median_final_rotation_error_rad": 0.1,
        "episode_final_success": [1] * successes + [0] * (100 - successes),
        "elapsed_s": 1.0,
    }


def test_three_seed_statistics_use_sample_sd_and_paired_differences():
    a = t3.statistics([0.6, 0.8, 1.0])
    assert a["mean"] == pytest.approx(0.8)
    assert a["sd"] == pytest.approx(0.2)
    b = t3.statistics([0.4, 0.6, 0.8])
    contrasts = t3.paired_contrasts(
        [
            {"task": "BlockRotateZ", "policy_id": "palm_star+kl", "success_rate": a},
            {"task": "BlockRotateZ", "policy_id": "full_graph+kl", "success_rate": b},
        ]
    )
    forward = next(row for row in contrasts if row["actor"] == "palm_star+kl")
    np.testing.assert_allclose(forward["success_rate"]["values"], [0.2] * 3)
    assert forward["success_rate"]["sd"] < 1e-15
    with pytest.raises(ValueError):
        t3.statistics([0.5, 0.6])


def test_retention_is_computed_within_seed_before_averaging():
    rows = []
    for seed, healthy, faulty in [(44, 25, 25), (42, 100, 50), (43, 50, 50)]:
        conditions = {mode: outcome(healthy if mode == "none" else faulty) for mode in t3.MODES}
        matrix = np.eye(6).tolist()
        rows.append(
            {
                "metadata": {
                    "task": "BlockRotateZ",
                    "policy_id": "palm_star+kl",
                    "model": "palm_star",
                    "distillation": True,
                    "seed": seed,
                },
                "fault_aggregate": t3.aggregate_faults(conditions),
                "jacobian": {
                    "mean_off_source_private_norm": seed / 100,
                    "rms_off_source_private_norm": seed / 50,
                    **{
                        f"{kind}_{stat}_frobenius": matrix
                        for kind in ("private", "touch")
                        for stat in ("mean", "rms")
                    },
                },
            }
        )
    cohorts, jacobians = t3.fault_cohorts(rows)
    noise = next(row for row in cohorts if row["fault_class"] == "touch_noise:4.0")
    assert noise["seeds"] == [42, 43, 44]
    assert noise["retention_ratio"]["values"] == [0.5, 1.0, 1.0]
    assert noise["retention_ratio"]["mean"] == pytest.approx(5 / 6)
    assert noise["retention_ratio"]["mean"] != pytest.approx(125 / 175)
    assert jacobians[0]["mean_off_source_private_norm"]["values"] == [0.42, 0.43, 0.44]


def test_archive_reuse_rejects_checkpoint_mismatch_and_conflicting_receipts():
    definition = {
        "task": "BlockRotateZ",
        "checkpoint": "actor.pt",
        "checkpoint_sha256": "right",
        "seed": 42,
        "distillation": False,
    }
    archived = {**outcome(80, t3.FIRST_B5), "checkpoint": "actor.pt", "checkpoint_sha256": "right"}
    sources = {
        "t2": {"runs": []},
        "b5": {"runs": [archived]},
        "provenance": {
            "b5": {"path": "b5.json", "sha256": "archive"},
            "t2": {"path": "t2.json", "sha256": "receipt"},
        },
    }
    reused = t3.archived_outcome(sources, definition, "healthy_b5")
    assert reused["success_rate"] == 0.8
    assert reused["source"]["origin"] == "verified_archive_reuse"
    sources["b5"]["runs"][0]["checkpoint_sha256"] = "wrong"
    with pytest.raises(ValueError, match="hash"):
        t3.archived_outcome(sources, definition, "healthy_b5")
    sources["b5"]["runs"][0]["checkpoint_sha256"] = "right"
    sources["t2"]["runs"] = [
        {
            "complete": True,
            "metadata": {**definition},
            "healthy_b5": outcome(79, t3.FIRST_B5),
            "fault_conditions": {},
        }
    ]
    with pytest.raises(ValueError, match="Conflicting"):
        t3.archived_outcome(sources, definition, "healthy_b5")


def test_completed_fault_receipt_requires_every_mode_and_healthy_denominator():
    definition = {"checkpoint_sha256": "hash", "fault_required": True}
    protocol = {"fixed": "protocol"}
    conditions = {mode: outcome(80) for mode in t3.MODES}
    document = {
        "protocol": protocol,
        "metadata": {"checkpoint_sha256": "hash", "fault_required": True},
        "healthy_b5": outcome(70, t3.FIRST_B5),
        "fault_conditions": conditions,
        "fault_aggregate": t3.aggregate_faults(conditions),
        "jacobian": {},
        "compute": {},
        "complete": True,
    }
    t3.validate_receipt(document, definition, protocol)
    changed = copy.deepcopy(document)
    del changed["fault_conditions"]["touch_noise:ff:4.0"]
    with pytest.raises(ValueError, match="every requested mode"):
        t3.validate_receipt(changed, definition, protocol)
    changed = copy.deepcopy(document)
    changed["fault_aggregate"]["touch_noise:4.0"]["retention_ratio"] = 0.5
    with pytest.raises(ValueError, match="Inconsistent"):
        t3.validate_receipt(changed, definition, protocol)


def test_receipt_writes_cannot_target_an_archived_prefix(tmp_path):
    for name in ("b5_reevaluation.json", "t1_measurement.json", "t2_seed42_gate.json"):
        with pytest.raises(ValueError, match="archived"):
            t3.save(tmp_path / name, {})
        assert not (tmp_path / name).exists()
    t3.save(tmp_path / "t3_unit_fixture.json", {"value": 1})
    assert (tmp_path / "t3_unit_fixture.json").is_file()
