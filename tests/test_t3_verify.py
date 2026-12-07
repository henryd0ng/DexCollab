"""Small audit guard tests; synthetic examples never become experiment artifacts."""

import copy
import importlib.util
import math
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("t3_verify_under_test", SCRIPTS / "t3_verify.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_audit_rejects_sem_and_reordered_training_seeds():
    record = {"values": [0.6, 0.8, 1.0], "mean": 0.8, "sd": 0.2, "n": 3}
    audit.verify_stats(record, [0.6, 0.8, 1.0], "reference")
    sem = copy.deepcopy(record)
    sem["sd"] /= math.sqrt(3)
    with pytest.raises(ValueError, match="numeric result"):
        audit.verify_stats(sem, [0.6, 0.8, 1.0], "SEM is not sample SD")
    with pytest.raises(ValueError, match="numeric result"):
        audit.verify_stats(record, [1.0, 0.8, 0.6], "wrong paired seed order")


def test_audit_rejects_unpaired_difference_sd_and_missing_reverse_contrast():
    from t3_evaluate import paired_contrasts, statistics

    cohorts = [
        {"task": "BlockRotateZ", "policy_id": "actor", "success_rate": statistics([.6, .8, 1.])},
        {"task": "BlockRotateZ", "policy_id": "reference", "success_rate": statistics([.4, .6, .8])},
    ]
    correct = paired_contrasts(cohorts)
    audit.verify_contrasts(correct, cohorts, False)
    unpaired = copy.deepcopy(correct)
    unpaired[0]["success_rate"]["sd"] = math.sqrt(.2 ** 2 + .2 ** 2)
    with pytest.raises(ValueError, match="numeric result"):
        audit.verify_contrasts(unpaired, cohorts, False)
    with pytest.raises(ValueError, match="contrast inventory"):
        audit.verify_contrasts(correct[:1], cohorts, False)


def test_audit_checks_retention_against_its_own_b4_health():
    from t3_evaluate import aggregate_faults

    conditions = {mode: {"success_rate": .8 if mode == "none" else .4,
                         "successes": 80 if mode == "none" else 40}
                  for mode in audit.MODES}
    receipt = {"fault_conditions": conditions, "fault_aggregate": aggregate_faults(conditions)}
    audit.verify_fault_aggregates(receipt)
    # Using an unrelated B5 denominator .5 must fail even when the reported
    # absolute fault success and all individual episode counts are unchanged.
    wrong = copy.deepcopy(receipt)
    wrong["fault_aggregate"]["lock_finger"]["retention_ratio"] = .4 / .5
    with pytest.raises(ValueError, match="healthy denominator"):
        audit.verify_fault_aggregates(wrong)
