"""Reporting invariants; fabricated unit fixtures are never experimental outputs."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "t3_reporting_under_test", ROOT / "scripts/t3_render_results.py"
)
reporting = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporting)


def test_training_seeds_are_the_statistical_units_and_deltas_are_paired():
    values = reporting.seed_stats([0.3, 0.5, 0.7])
    assert values["mean"] == pytest.approx(0.5)
    assert values["sd"] == pytest.approx(0.2)
    differences = reporting.paired_values([0.3, 0.5, 0.7], [0.2, 0.3, 0.4])
    np.testing.assert_allclose(differences, [0.1, 0.2, 0.3])
    assert reporting.seed_stats(differences)["sd"] == pytest.approx(0.1)
    for invalid in ([0.4, 0.5], [0.4, np.nan, 0.5], [0.4, 0.5, np.inf]):
        with pytest.raises(ValueError, match="three finite"):
            reporting.seed_stats(invalid)


def test_reporting_rejects_partial_cohorts_and_wrong_episode_schedule():
    document = {
        "complete": True,
        "runs": [
            {
                "metadata": {"task": "BlockRotateZ", "policy_id": "full_graph", "seed": seed},
                "healthy_b5": {"first_seed": 420000000, "episodes": 100, "success_rate": 0.5},
            }
            for seed in (44, 42, 43)
        ],
    }
    groups = reporting.grouped_runs(document)
    assert [r["metadata"]["seed"] for r in groups["BlockRotateZ", "full_graph"]] == [42, 43, 44]
    assert reporting.healthy_values(groups, "BlockRotateZ", "full_graph") == [0.5] * 3
    document["runs"][0]["healthy_b5"]["first_seed"] = 240000000
    with pytest.raises(ValueError, match="B5 episode schedule"):
        reporting.healthy_values(groups, "BlockRotateZ", "full_graph")
    document["runs"].pop()
    with pytest.raises(ValueError, match="Missing or duplicate"):
        reporting.grouped_runs(document)
    document["complete"] = False
    with pytest.raises(ValueError, match="complete evaluation"):
        reporting.grouped_runs(document)


def test_figure6_uses_exact_frozen_cut_scores_and_archived_success():
    theory = reporting.load(ROOT / "results/logs/t1_jacobian_topology.json")
    b5 = reporting.load(ROOT / "results/logs/b5_reevaluation.json")
    panels = reporting.figure6_data(theory, b5)
    for panel in panels:
        frozen = theory["tasks"][panel["task"]]
        assert panel["rho"] == pytest.approx(frozen["spearman"]["l2"]["rho_cut_vs_success"])
        for point, original in zip(panel["points"], frozen["phase1_topologies"], strict=True):
            assert point["cut_energy"] == original["l2"]
            assert point["success"]["values"] == original["b5_success_per_seed"]
    changed = copy.deepcopy(theory)
    changed["tasks"]["BlockRotateZ"]["phase1_topologies"][0]["b5_success_per_seed"][0] += 0.01
    with pytest.raises(AssertionError):
        reporting.figure6_data(changed, b5)


def test_latex_and_markdown_share_values_and_escape_control_characters():
    result = reporting.table("Noise σ=4", ["Policy", "Rate (%)"], [["a_b & c", "12 ± 3"]])
    assert "| a_b & c | 12 ± 3 |" in result
    assert r"a\_b \& c & 12 $\pm$ 3 \\" in result
    assert r"Rate (\%)" in result
    assert r"\caption{Noise $\sigma$=4}" in result
    with pytest.raises(ValueError, match="Ragged"):
        reporting.table("invalid", ["one", "two"], [["one"]])


def ledger_fixture():
    """Small artificial arithmetic inputs, never serialized as research evidence."""
    training = {
        "complete": True,
        "planned_budget": {"inherited_topology_design_teacher_steps": 6_000_000},
        "runs": [
            {
                "task": "BlockRotateZ" if index < 3 else "EggRotate",
                "inherited_topology_design_steps": 3_000_000 if index < 6 else 0,
                "reused_training": index < 2,
                "steps": 1_000_000,
                "eval_steps": 2,
                "updates": 3,
                "elapsed_s": 4,
                "checkpoint_sha256": f"student{index}",
                "teacher_sha256": f"baseline{index % 6}",
                "teacher_training_steps": 1_000_000,
            }
            for index in range(15)
        ],
    }
    new = {"episodes": 100, "source": "new_t3_frozen_evaluation"}
    old = {"episodes": 100, "source": {"path": "archived", "sha256": "verified"}}
    receipt = {
        "healthy_b5": new,
        "fault_conditions": {"none": new, "lock_finger:ff": old},
        "new_evaluation_steps": 20000,
        "reused_evaluation_steps": 10000,
    }
    actor_rows = [
        {
            "metadata": {
                "checkpoint_sha256": f"baseline{index}" if index < 36 else f"student{index - 36}",
                "distillation": index >= 36,
                "actor_training_steps": 1_000_000,
            },
            "healthy_b5": new if index == 0 else old,
        }
        for index in range(51)
    ]
    actor_rows[0].update(receipt)
    matrix = {
        "runs": actor_rows,
        "training_budget": {
            "new_t3_student_steps": 13_000_000,
            "reused_t2_student_steps": 2_000_000,
            "new_t3_internal_eval_steps": 26,
            "reused_t2_internal_eval_steps": 4,
            "unique_existing_teacher_steps": 6_000_000,
        },
        "evaluation_budget": {"new_all_frozen_steps": 20000, "reused_all_frozen_steps": 510000},
    }
    faults = {"runs": [receipt]}
    return training, matrix, faults


def test_interaction_ledger_deduplicates_teacher_and_full_receipt_reuse():
    training, matrix, faults = ledger_fixture()
    ledger = reporting.compute_ledger(training, matrix, faults)
    assert ledger["new_frozen_evaluation_steps"] == 20000
    assert ledger["reused_frozen_evaluation_steps"] == 510000
    assert ledger["unique_reused_teacher_training_steps"] == 6_000_000
    assert ledger["inherited_topology_design_teacher_steps"] == 6_000_000
    assert ledger["logical_teacher_references_across_students"] == 15_000_000
    assert ledger["new_student_training_steps"] == 13_000_000
    assert ledger["reused_t2_student_training_steps"] == 2_000_000
    assert ledger["historical_phase1_baseline_training_steps"] == 36_000_000
    assert ledger["distinct_cohort_actor_training_steps"] == 51_000_000
    matrix["evaluation_budget"]["new_all_frozen_steps"] += 10000
    with pytest.raises(ValueError, match="double count or mismatch"):
        reporting.compute_ledger(training, matrix, faults)


def test_final_ledger_cannot_promote_an_unfinished_training_grid():
    training, matrix, faults = ledger_fixture()
    training["complete"] = False
    with pytest.raises(ValueError, match="all authorized training"):
        reporting.compute_ledger(training, matrix, faults)


def test_design_history_comes_from_manifest_and_counts_each_task_once():
    training, _, _ = ledger_fixture()
    for row in training["runs"]:
        row["sample_budget"] = {"topology_design_inherited_teacher_steps": 0}
    assert reporting.inherited_design_steps(training) == 6_000_000
    training["runs"][0]["inherited_topology_design_steps"] = 31
    with pytest.raises(ValueError, match="within task"):
        reporting.inherited_design_steps(training)


def test_cohort_training_budget_rejects_a_teacher_outside_baseline_history():
    training, matrix, _ = ledger_fixture()
    training["runs"][0]["teacher_sha256"] = "unaccounted_teacher"
    with pytest.raises(ValueError, match="subset of the Phase 1"):
        reporting.cohort_training_ledger(matrix, training)


def test_figure6_sidecar_refreshes_after_final_regeneration(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "LOGS", tmp_path)
    theory, baseline = tmp_path / "theory.json", tmp_path / "baseline.json"
    theory.write_text("unit fixture")
    baseline.write_text("unit fixture")
    for digest in ("old", "new"):
        artifact = {"outputs": {"pdf": {"sha256": digest}}}
        reporting.save_figure6_record([], artifact, theory, baseline)
        record = reporting.load(tmp_path / "t3_figure6.json")
        assert record["figure"] == artifact
        assert record["sources"][str(theory)] == reporting.digest(theory)


def test_runtime_disclosure_rejects_uncharged_new_preflight_interactions():
    runtime = reporting.load(ROOT / "results/logs/t3_runtime_environment.json")
    legacy = reporting.load(ROOT / "results/logs/t1_runtime_environment.json")
    preflight = reporting.load(ROOT / "results/logs/t3_preflight.json")
    paragraphs = "\n".join(reporting.runtime_notes(runtime, legacy, preflight))
    assert "CPU FP32 action-fingerprint" in paragraphs
    assert "GPU training determinism" in paragraphs
    changed = copy.deepcopy(preflight)
    changed["new_environment_steps"] = 1
    with pytest.raises(ValueError, match="zero new steps"):
        reporting.runtime_notes(runtime, legacy, changed)
