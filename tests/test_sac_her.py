"""Training and checkpoint invariants of the centralized SAC learner."""

import io

import numpy as np
import pytest
import torch

from dexcollab.algos.sac_her import (
    SACLearner,
    build_actor,
    load_actor_checkpoint,
    mono_mask_indices,
    soft_bellman_target,
)
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec


def sample_batch(size=16):
    rng = np.random.default_rng(18)

    def values(width):
        return rng.normal(size=(size, width)).astype("float32")

    return {
        "obs": values(153),
        "next_obs": values(153),
        "goal": values(7),
        "achieved": values(7),
        "next_achieved": values(7),
        "action": np.tanh(values(20)),
        "reward": values(1),
        "terminated": np.zeros((size, 1), dtype=bool),
    }


def test_continuing_timeout_bootstraps_only_terminal_masks_target():
    reward = torch.tensor([[-1.0], [-1.0]])
    # Row 1 is a valid transition at the time limit; row 2 is a true termination.
    actual = soft_bellman_target(
        reward,
        torch.tensor([[0.0], [1.0]]),
        0.9,
        torch.tensor([[2.0], [8.0]]),
        torch.tensor([[3.0], [7.0]]),
        torch.tensor(0.5),
        torch.tensor([[-2.0], [-2.0]]),
    )
    torch.testing.assert_close(actual, torch.tensor([[1.7], [-1.0]]))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_update_polyak_and_checkpoint_continuation(device):
    torch.manual_seed(5)
    learner = SACLearner(actor_hidden=(24,), critic_hidden=(24,), tau=0.1, device=device)
    b = sample_batch()
    learner.update_normalizer(b["obs"], b["achieved"], b["goal"])
    initial_target = [p.detach().clone() for p in learner.target_critic.parameters()]
    initial_alpha = learner.log_alpha.detach().clone()
    metrics = learner.update(b)
    for p, previous, online in zip(
        learner.target_critic.parameters(), initial_target, learner.critic.parameters()
    ):
        torch.testing.assert_close(p, torch.lerp(previous, online, 0.1))
        assert p.grad is None
    assert torch.isfinite(torch.stack(list(metrics.values()))).all()
    assert all(not v.requires_grad and v.ndim == 0 for v in metrics.values())
    assert learner.log_alpha != initial_alpha
    # Three eager warmups, then at least two distinct graph replays on CUDA.
    for _ in range(5):
        learner.update(b)
    assert learner.critic_optimizer.state[next(learner.critic.parameters())]["step"] == 6
    args = (b["obs"], b["achieved"], b["goal"])
    action = learner.act(*args, deterministic=True)
    assert action.shape == (16, 20) and (abs(action) <= 1).all()
    checkpoint = io.BytesIO()
    torch.save(learner.state_dict(), checkpoint)
    checkpoint.seek(0)
    other = SACLearner(actor_hidden=(24,), critic_hidden=(24,), device=device)
    other.load_state_dict(torch.load(checkpoint))
    np.testing.assert_array_equal(other.act(*args, deterministic=True), action)
    assert other.num_updates == learner.num_updates and other.tau == learner.tau
    assert other.log_alpha.item() == learner.log_alpha.item()
    for a, b_param in zip(learner.target_critic.parameters(), other.target_critic.parameters()):
        torch.testing.assert_close(a, b_param)
    # Actual initialized optimizer moments, step counts, and stochastic sampling survive restart.
    for optimizer_name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
        originals = getattr(learner, optimizer_name).state.values()
        restored = getattr(other, optimizer_name).state.values()
        for original, reloaded in zip(originals, restored, strict=True):
            for key, value in original.items():
                torch.testing.assert_close(value, reloaded[key])
    expected = learner.act(*args)
    checkpoint.seek(0)
    other.load_state_dict(torch.load(checkpoint))
    np.testing.assert_array_equal(other.act(*args), expected)


@pytest.mark.parametrize("model", ["monolithic_mlp", "palm_star"])
def test_masked_policy_checkpoint_and_cuda_capture(model, tmp_path):
    spec = ShadowHandSpec.load()
    architecture = (
        {"actor_hidden_dims": [13], "critic_hidden_dims": [11]}
        if model == "monolithic_mlp"
        else {
            "local_enc_dims": [11],
            "head_hidden_dims": [7],
            "msg_dim": 4,
            "critic_hidden_dims": [11],
        }
    )
    args = {"model": model, "obs_regime": "shared", "mask_touch": True}
    actor = build_actor(spec, model, architecture, "shared", True)
    learner = SACLearner(
        actor=actor,
        device="cuda",
        critic_hidden=(11,),
        mono_mask=mono_mask_indices(spec, model, True),
        capture_actions=True,
    )
    b = sample_batch()
    raw, achieved, goal = (b[k] for k in ("obs", "achieved", "goal"))
    learner.update_normalizer(raw, achieved, goal)
    for _ in range(5):
        learner.act(raw, achieved, goal)
        learner.act(raw, achieved, goal, deterministic=True)
        metrics = learner.update(b)
    assert torch.isfinite(torch.stack(list(metrics.values()))).all()
    path = tmp_path / "checkpoint.pt"
    meta = {"args": args, "architecture": architecture}
    torch.save({"config": meta, "learner": learner.state_dict(), "steps": 128, "updates": 5}, path)
    with pytest.raises(ValueError, match="Checkpoint step or update count"):
        load_actor_checkpoint(path, expected_progress=(128, 4))
    policy, metadata = load_actor_checkpoint(path, device="cuda", expected_progress=(128, 5))
    assert metadata == meta and not hasattr(policy, "critic")
    action = learner.act(raw, achieved, goal, deterministic=True)
    altered = raw.copy()
    for node in spec.nodes.values():
        altered[:, node.touch_indices] += 29
    for _ in range(5):
        np.testing.assert_allclose(
            policy.act(altered, achieved, goal, deterministic=True), action, atol=1e-6, rtol=1e-6
        )
