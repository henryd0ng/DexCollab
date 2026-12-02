import numpy as np
import pytest
import torch
from gymnasium_robotics.utils import rotations

from dexcollab.models.monolithic import MonolithicActor, RunningMeanStd, TwinQCritic, goal_features


def test_relative_orientation_matches_official_hamilton_product():
    rng = np.random.default_rng(752)
    achieved = rng.normal(size=(16, 7))
    desired = rng.normal(size=(16, 7))
    for pose in (achieved, desired):
        pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    desired[0, 3:] = -achieved[0, 3:]
    reference = rotations.quat_mul(achieved[:, 3:], rotations.quat_conjugate(desired[:, 3:]))
    raw = torch.randn((len(achieved), 153), dtype=torch.float64)
    features = goal_features(raw, torch.from_numpy(achieved), torch.from_numpy(desired))
    assert features.shape == (len(raw), 164)
    torch.testing.assert_close(features[:, :153], raw)
    np.testing.assert_array_equal(features[:, 153:160], desired)
    np.testing.assert_allclose(features[:, -4:], reference, rtol=1e-12, atol=1e-12)
    assert features[0, -4].item() == pytest.approx(-1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_running_moments_freeze_and_roundtrip(device):
    x = torch.tensor([[1, 7, -3], [3, 7, 3], [5, 7, 1], [8, 7, -2]], device=device).float()
    norm = RunningMeanStd(3, clip=2.0, std_floor=0.2).to(device)
    norm.update(x[:1])
    norm.update(x[1:].reshape(1, 3, 3))
    assert norm.count.item() == 4
    torch.testing.assert_close(norm.mean, x.double().mean(0))
    torch.testing.assert_close(norm.var, x.double().var(0, correction=0))
    inputs = torch.cat((x, x + 100), dim=0)
    actual = norm(inputs)
    expected = ((inputs - x.mean(0)) / x.std(0, correction=0).clamp_min(0.2)).clamp(-2, 2)
    torch.testing.assert_close(actual, expected)
    restored = RunningMeanStd(3, clip=2.0, std_floor=0.2).to(device)
    restored.load_state_dict(norm.state_dict())
    torch.testing.assert_close(restored(inputs), actual)
    assert norm.count.item() == restored.count.item() == 4


def test_squashed_policy_density_and_reparameterization():
    torch.manual_seed(191)
    actor = MonolithicActor(7, 3, (11, 13)).double()
    x = torch.randn((32, 7), dtype=torch.float64)
    a, logp = actor.sample(x)
    hidden = actor.trunk(x)
    mu = actor.mu(hidden)
    torch.testing.assert_close(actor(x), mu.tanh())
    dist = torch.distributions.Normal(mu, actor.log_std(hidden).clamp(-5, 2).exp())
    expected = (dist.log_prob(a.atanh()) - (1 - a.square()).log()).sum(-1, keepdim=True)
    torch.testing.assert_close(logp, expected)
    assert logp.shape == (32, 1)
    assert a.abs().max() <= 1
    a.sum().backward()
    for head in (actor.mu, actor.log_std):
        assert head.weight.grad.abs().sum() > 0


def test_saturated_actions_have_finite_log_probability():
    actor = MonolithicActor(3, 2, (4,))
    with torch.no_grad():
        actor.mu.bias.copy_(torch.tensor([-100.0, 100.0]))
        actor.log_std.bias.copy_(torch.tensor([-30.0, 30.0]))
    a, logp = actor.sample(torch.zeros(64, 3))
    assert (a.abs() == 1).all()
    assert torch.isfinite(logp).all()
    logp.sum().backward()
    assert torch.isfinite(actor.mu.bias.grad).all()


def test_critics_are_independent_and_differentiate_actions():
    torch.manual_seed(135)
    critic = TwinQCritic(5, 2, (12, 16))
    x = torch.randn(8, 5)
    a = torch.zeros((8, 2), requires_grad=True)
    q1, q2 = critic(x, a)
    assert q1.shape == q2.shape == (8, 1)
    assert all(
        p1.data_ptr() != p2.data_ptr()
        for p1, p2 in zip(critic.q1.parameters(), critic.q2.parameters(), strict=True)
    )
    assert not torch.equal(q1, q2)
    for q in (q1, q2):
        (grad,) = torch.autograd.grad(q.sum(), a, retain_graph=True)
        assert grad.abs().sum() > 0
