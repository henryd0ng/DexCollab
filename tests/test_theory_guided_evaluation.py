"""Guard paired schedules, frozen reference reuse and finger-weighted T2 reporting."""

import copy
import runpy
from pathlib import Path
from statistics import mean

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_theory_guided.py"


@pytest.fixture(scope="module")
def evaluation_module():
    return runpy.run_path(str(SCRIPT))


def test_reference_reuse_preserves_separate_b4_b5_denominators(evaluation_module):
    module = evaluation_module
    sources = module["read_sources"]()
    definition = module["run_definition"]("phase1_monolithic_mlp_s42", sources)
    assert definition["checkpoint"].endswith("monolithic_mlp_s42_retry1.pt")
    b5 = module["archived_outcome"](sources, definition, "healthy_b5")
    b4 = module["archived_outcome"](sources, definition, "fault_b4")
    assert (b5["first_seed"], b4["first_seed"]) == (420000000, 240000000)
    assert (b5["successes"], b4["successes"]) == (86, 91)
    assert module["archived_outcome"](sources, definition, "fault_b4", "touch_noise:ff:4.0") is None
    changed = copy.deepcopy(b4)
    changed["successes"] += 1
    with pytest.raises(ValueError, match="paired evaluation"):
        module["validate_outcome"](changed, module["FIRST_B4"])
    with pytest.raises(ValueError, match="paired evaluation"):
        module["validate_outcome"](b4, module["FIRST_B5"])


def test_fault_aggregation_uses_equal_fingers_and_zero_denominator(evaluation_module):
    module = evaluation_module
    conditions = {
        mode: {"success_rate": (index + 1) / 100, "successes": index + 1}
        for index, mode in enumerate(module["MODES"])
    }
    assert len(conditions) == 30
    summary = module["aggregate_faults"](conditions)
    lock_modes = [mode for mode in conditions if mode.startswith("lock_finger:")]
    expected = mean(conditions[mode]["success_rate"] for mode in lock_modes)
    assert summary["lock_finger"]["success_rate"] == expected
    assert summary["lock_finger"]["retention_ratio"] == expected / 0.01
    assert len(summary["lock_finger"]["fault_modes"]) == 4
    assert len(summary["touch_noise:4.0"]["fault_modes"]) == 5
    conditions["none"] = {"success_rate": 0, "successes": 0}
    assert all(
        row["retention_ratio"] is None for row in module["aggregate_faults"](conditions).values()
    )
    conditions.pop("touch_noise:ff:4.0")
    with pytest.raises(ValueError, match="every requested mode"):
        module["aggregate_faults"](conditions)


def test_t1_bank_is_shared_and_archived_log_paths_are_protected(evaluation_module, tmp_path):
    module = evaluation_module
    sources = module["read_sources"]()
    bank, times = module["state_bank"](sources)
    assert [array.shape for array in bank] == [(48, 101, 153), (48, 101, 7), (48, 100, 7)]
    assert len(times) * len(bank[0]) == 240
    old = tmp_path / "b4_fault_tolerance.json"
    old.write_text("protected")
    with pytest.raises(ValueError, match="t2_"):
        module["save"](old, {"changed": True})
    assert old.read_text() == "protected"
