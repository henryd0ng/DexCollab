"""Acceptance tests for per-checkpoint budgets and paired training-seed summaries."""

import pytest
import torch

from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.graph_policy import GraphActor
from dexcollab.models.monolithic import MonolithicActor
from dexcollab.utils.metrics import (
    across_seeds,
    bandwidth_frontier,
    learning_curve_auc,
    paired_contrasts,
    profile_compute,
)


def test_auc_weights_native_interaction_intervals():
    rows = [{"steps": t, "success_rate": v} for t, v in [(0, 0), (2, 1), (10, 1)]]
    assert learning_curve_auc(rows, 10) == pytest.approx(0.9)
    for invalid in (rows[1:], rows[:-1], rows + rows[-1:]):
        with pytest.raises(ValueError):
            learning_curve_auc(invalid, 10)


def test_profile_is_single_deterministic_forward_and_restores_mode():
    actor = MonolithicActor(7, 2, [5])
    out = profile_compute(actor, torch.arange(7, dtype=torch.float32)[None], repeats=2)
    assert actor.training
    assert out["forward_repeats"] == 2 and out["mean_forward_ms"] > 0
    assert out["single_forward_per_s"] == pytest.approx(1000 / out["mean_forward_ms"])
    assert out["total_parameters"] == (7 + 1) * 5 + 2 * (5 + 1) * 2
    assert out["deterministic_flops"] == 2 * (7 * 5 + 5 * 2)
    assert out["communication_bits_per_s"] == 0
    with pytest.raises(ValueError):
        profile_compute(actor, torch.empty(2, 7))


def test_cpu_graph_profile_records_device_and_thread_count():
    hand = ShadowHandSpec.load()
    actor = GraphActor(hand, "full_graph", "hub_only", local_enc_dims=(8,), head_hidden_dims=(8,))
    example = torch.ones(1, actor.feature_dim)
    out = profile_compute(actor, example, repeats=2)
    assert out["device"] == "cpu" and out["device_name"]
    assert out["torch_cpu_intraop_threads"] == torch.get_num_threads()
    assert out["torch_cpu_interop_threads"] == torch.get_num_interop_threads()
    assert out["forward_batch_size"] == 1
    assert out["single_forward_per_s"] == pytest.approx(2 / out["total_forward_s"])


def test_paired_differences_and_nondominance():
    # Controlled numbers exercise the statistical formulas, independent of measured runs.
    cells = []
    for regime, mask, gap in [
        ("shared", False, 0.1),
        ("hub_only", False, 0.2),
        ("shared", True, 0.3),
    ]:
        for model, bandwidth, offset in [
            ("no_comm", 0, 0.0),
            ("full_graph", 480, gap),
            ("thumb_star", 160, gap),
            ("palm_star", 160, gap),
            ("adjacent_chain", 160, -0.1),
        ]:
            scores = across_seeds([0.5 + offset, 0.6 + offset, 0.7 + offset])
            cells.append(
                {
                    "model": model,
                    "communication_scalars": bandwidth,
                    "obs_regime": regime,
                    "mask_touch": mask,
                    "success_rate": scores,
                    "normalized_auc": scores,
                    "seeds": [42, 43, 44],
                }
            )
    assert set(bandwidth_frontier(cells)) == {"no_comm", "thumb_star", "palm_star"}
    diffs = paired_contrasts(cells)
    assert diffs["H2.masked-minus-shared-gap"]["success_rate"]["values"] == pytest.approx([0.2] * 3)
    assert diffs["H2.hub-only-minus-shared-gap"]["normalized_auc"]["mean"] == pytest.approx(0.1)
    cells[0]["seeds"] = [44, 43, 42]
    with pytest.raises(ValueError):
        paired_contrasts(cells)
