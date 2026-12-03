"""Algebra and held-out split checks for the replay diagnostics."""

import numpy as np
import torch

from dexcollab.algos.sac_her import ActorPolicy
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.graph_policy import GraphActor
from dexcollab.utils.theory import _fit_predict, angular_increments, jacobian_blocks


def test_world_rotation_and_quaternion_sign():
    # Start at 90° about x, then rotate 90° about z in the world frame.
    orientation = np.array([[[2**-0.5, 2**-0.5, 0, 0], [-0.5, -0.5, -0.5, -0.5]]])
    expected = [[[0.0, 0.0, np.pi / 2]]]
    np.testing.assert_allclose(angular_increments(orientation), expected, atol=1e-12)
    orientation[:, 1] *= -1
    np.testing.assert_allclose(angular_increments(orientation), expected, atol=1e-12)
    orientation[:, 1] = -orientation[:, 0]
    np.testing.assert_array_equal(angular_increments(orientation), [[[0, 0, 0]]])


def test_heldout_episodes_do_not_enter_ridge_preprocessing_or_fit():
    x = np.arange(6.0).reshape(3, 2, 1)
    y = 2 * x - 1
    test = np.array([False, True, False])
    a, _ = _fit_predict(x, y, test, 0.01)
    y[test] = 1e9
    b, _ = _fit_predict(x, y, test, 0.01)
    np.testing.assert_array_equal(a, b)
    # Changing the other held-out row cannot affect this row's prediction.
    x[test, 1] = -1e8
    c, _ = _fit_predict(x, y, test, 0.01)
    np.testing.assert_array_equal(a[:, 0], c[:, 0])


def test_jacobians_hold_other_nodes_and_masked_touch_fixed():
    spec = ShadowHandSpec.load()
    actor = GraphActor(spec, "no_comm", mask_touch=True, local_enc_dims=(4,), head_hidden_dims=(4,))
    policy = ActorPolicy(actor, actor.feature_dim, "cpu")
    with torch.no_grad():
        for p in actor.parameters():
            p.fill_(0.05)
    obs = np.zeros((1, 2, spec.observation_dim), dtype=np.float32)
    pose = np.zeros((1, 2, spec.goal_dim), dtype=np.float32)
    pose[..., 3] = 1.0
    jac = jacobian_blocks(policy, spec, obs, pose, pose[:, :-1], "no_comm", [0])
    assert jac["frames"] == 1
    np.testing.assert_array_equal(jac["other_nodes_mean_frobenius"], np.zeros(6))
    np.testing.assert_array_equal(jac["touch_mean_frobenius"], np.zeros((6, 6)))
    assert (np.diag(jac["private_mean_frobenius"]) > 0).all()
