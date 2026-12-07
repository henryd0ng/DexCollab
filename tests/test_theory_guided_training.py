"""Exact teacher KL, isolated gradients, annealing and Phase 1 compatibility gates."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Normal, kl_divergence

from dexcollab.algos.sac_her import (
    ActorPolicy,
    SACLearner,
    distillation_weight,
    gaussian_kl_teacher_student,
    load_distillation_teacher,
)
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.graph_policy import GraphActor
from dexcollab.models.monolithic import MonolithicActor, goal_features


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def batch(size=12):
    rng = np.random.default_rng(812)
    values = lambda width: rng.normal(size=(size, width)).astype(np.float32)
    return {
        "obs": values(153), "next_obs": values(153), "goal": values(7),
        "achieved": values(7), "next_achieved": values(7), "action": np.tanh(values(20)),
        "reward": values(1), "terminated": np.zeros((size, 1), dtype=np.float32),
    }


def learners(device, spectral=False):
    spec = ShadowHandSpec.load()
    teacher = ActorPolicy(MonolithicActor(164, 20, (16,)), 164, device)
    with torch.no_grad():
        teacher.normalizer.offset.fill_(0.3)
        teacher.normalizer.inv_std.fill_(0.7)
    actor = GraphActor(spec, "jacobian_mst_block", local_enc_dims=(8,),
                       head_hidden_dims=(8,), msg_spectral_norm=spectral)
    learner = SACLearner(actor=actor, critic_hidden=(16,), device=device,
                         teacher=teacher, distill_coef=0.1, distill_end_steps=100)
    return teacher, learner


def test_closed_form_kl_matches_distribution_and_detaches_teacher():
    torch.manual_seed(155)
    teacher_mean = torch.randn(4, 20, dtype=torch.double, requires_grad=True)
    teacher_log = torch.randn(4, 20, dtype=torch.double, requires_grad=True) * 8
    teacher_log.retain_grad()
    student_mean = torch.randn(4, 20, dtype=torch.double, requires_grad=True)
    student_log = torch.randn(4, 20, dtype=torch.double, requires_grad=True)
    actual = gaussian_kl_teacher_student(teacher_mean, teacher_log, student_mean, student_log)
    expected = kl_divergence(
        Normal(teacher_mean, teacher_log.clamp(-5, 2).exp()),
        Normal(student_mean, student_log.clamp(-5, 2).exp()),
    ).mean()
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.backward()
    assert teacher_mean.grad is None and teacher_log.grad is None
    assert student_mean.grad.abs().sum() > 0 and student_log.grad.abs().sum() > 0
    assert torch.isfinite(actual)


def test_linear_schedule_exactly_zero_at_and_after_cutoff():
    assert distillation_weight(0, 0.1, 500_000) == 0.1
    assert distillation_weight(250_000, 0.1, 500_000) == 0.05
    assert distillation_weight(500_000, 0.1, 500_000) == 0
    assert distillation_weight(10**9, 0.1, 500_000) == 0
    for args in ((-1, 0.1, 100), (0, -1, 100), (0, float("nan"), 100), (0, 1, 0)):
        with pytest.raises(ValueError):
            distillation_weight(*args)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("spectral", [False, True])
def test_distillation_only_changes_student_and_uses_frozen_teacher_scale(device, spectral):
    teacher, learner = learners(device, spectral)
    b = batch()
    learner.update_normalizer(b["obs"], b["achieved"], b["goal"])
    frozen = {name: copy.deepcopy(getattr(teacher, name).state_dict())
              for name in ("actor", "normalizer")}
    raw = goal_features(*(learner._tensor(b[k]) for k in ("obs", "achieved", "goal")))
    loss = learner.distillation_loss(raw)
    with torch.no_grad():
        teacher_params = teacher.actor.distribution(teacher.normalizer(raw))
    student_params = learner.actor.distribution(learner.normalizer(raw))
    expected = gaussian_kl_teacher_student(*teacher_params, *student_params)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    learner.actor_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in learner.actor.parameters())
    assert all(p.grad is None and not p.requires_grad for p in teacher.actor.parameters())
    student_ids = {id(p) for group in learner.actor_optimizer.param_groups for p in group["params"]}
    assert not student_ids.intersection(id(p) for p in teacher.actor.parameters())
    del loss, expected, student_params
    for step in (10, 20, 30, 40, 50):
        learner.set_env_steps(step)
        metrics = learner.update(b)
        assert metrics["distill_weight"].item() == pytest.approx(0.1 * (1 - step / 100))
        torch.testing.assert_close(metrics["actor_loss"],
                                   metrics["sac_actor_loss"] + metrics["distill_weighted_kl"])
        assert torch.isfinite(torch.stack(list(metrics.values()))).all()
        if spectral:
            assert torch.linalg.svdvals(learner.actor.messages.weight).amax().item() <= 1.001
    assert learner._graph is not None if device == "cuda" else learner._graph is None
    for name, previous in frozen.items():
        for key, value in getattr(teacher, name).state_dict().items():
            torch.testing.assert_close(value, previous[key], rtol=0, atol=0)
    assert all(p.grad is None for p in teacher.actor.parameters())

    # Once annealed out, a teacher that would throw must never be evaluated,
    # including after warming and recapturing the pure-SAC update graph.
    def forbidden(_):
        raise AssertionError("Teacher used after annealing cutoff")

    teacher.actor.distribution = forbidden
    learner.set_env_steps(100)
    assert learner.distill_weight.item() == 0 and learner._graph is None
    for step in range(100, 106):
        learner.set_env_steps(step)
        metrics = learner.update(b)
        assert metrics["distill_weight"].item() == metrics["distill_kl"].item() == 0
        assert metrics["distill_weighted_kl"].item() == 0
        torch.testing.assert_close(metrics["actor_loss"], metrics["sac_actor_loss"], rtol=0, atol=0)
    assert learner.critic_optimizer.state[next(learner.critic.parameters())]["step"] == 11
    saved = learner.state_dict()
    assert "teacher" not in saved and "distillation" in saved
    assert all(not k.startswith("teacher") for k in saved["actor"])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_teacher_metadata_rejects_cross_seed_and_preserves_initialization_rng(device):
    path = "results/checkpoints/b3_block_shared_touch_monolithic_mlp_s42_retry1.pt"
    torch.manual_seed(919)
    before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    teacher = load_distillation_teacher(path, seed=42, task="BlockRotateZ", device=device)
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
    if cuda_before is not None:
        torch.testing.assert_close(torch.cuda.get_rng_state(), cuda_before, rtol=0, atol=0)
    assert teacher.checkpoint_info["steps"] == 1_000_000
    assert teacher.checkpoint_info["seed"] == 42
    with pytest.raises(ValueError, match="seed"):
        load_distillation_teacher(path, seed=43, task="BlockRotateZ")
    with pytest.raises(ValueError, match="task"):
        load_distillation_teacher(path, seed=42, task="EggRotate")
    with pytest.raises(ValueError, match="1M-step"):
        load_distillation_teacher(
            "results/checkpoints/b3_block_shared_touch_monolithic_mlp_s42.pt",
            seed=42, task="BlockRotateZ",
        )


def test_72_phase1_checkpoint_action_fingerprints_are_unchanged():
    path = Path(__file__).resolve().parents[1] / "scripts/check_phase1_compatibility.py"
    spec = importlib.util.spec_from_file_location("phase1_compatibility", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.verify_fingerprints() == 72
