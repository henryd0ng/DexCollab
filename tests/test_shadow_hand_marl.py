"""Real-environment tests for anatomical ownership, visibility and deployment faults."""

import numpy as np
import pytest

from dexcollab.envs.shadow_hand_marl import ShadowHandMARL
from dexcollab.envs.shadow_hand_spec import AGENTS


def test_anatomical_partition_covers_exact_official_channels():
    with ShadowHandMARL() as env:
        env.reset(seed=3)
        model = env.unwrapped.model
        nodes = env.hand_spec.nodes
        exposed = list(env.unwrapped._touch_sensor_id)
        robot_joints = [i for i in range(model.njnt) if model.joint(i).name.startswith("robot0:")]
        for field, full in [
            ("joint_ids", robot_joints),
            ("action_indices", range(model.nu)),
            ("sensor_ids", exposed),
        ]:
            collected = [i for node in nodes.values() for i in getattr(node, field)]
            assert sorted(collected) == sorted(full)
        assert [len(nodes[n].joint_ids) for n in AGENTS] == [5, 4, 4, 4, 5, 2]
        assert [len(nodes[n].action_indices) for n in AGENTS] == [5, 3, 3, 3, 4, 2]
        assert [len(nodes[n].sensor_ids) for n in AGENTS] == [15, 17, 17, 17, 18, 8]
        for name, branch in zip(AGENTS, ("th", "ff", "mf", "rf", "lf", "wr"), strict=True):
            node = nodes[name]
            for idx in node.joint_ids:
                assert model.joint(idx).name.startswith(f"robot0:{branch.upper()}J")
            for idx in node.action_indices:
                target = model.joint(model.actuator_trnid[idx, 0]).id
                assert target in node.joint_ids
            for idx in node.sensor_ids:
                site = model.sensor_objid[idx]
                body = model.body(model.site_bodyid[site]).name
                assert body.startswith("robot0:" + ("palm" if name == "palm_wrist" else branch))


@pytest.mark.parametrize("regime", ["shared", "hub_only"])
def test_visibility_under_global_perturbation(regime):
    with ShadowHandMARL(obs_regime=regime) as env:
        local, _ = env.reset(seed=10)
        assert env.observation_space.contains(local)
        obs = env.unwrapped._get_obs()
        changed = {k: v.copy() for k, v in obs.items()}
        changed["achieved_goal"] += 3
        changed["observation"][env.hand_spec.pose_slice] = changed["achieved_goal"]
        changed["desired_goal"] -= 7
        changed["observation"][env.hand_spec.velocity_slice] += 2
        projected = env.hand_spec.local_observations(changed, obs_regime=regime)
        for name in AGENTS:
            if regime == "shared" or name == "palm_wrist":
                np.testing.assert_array_equal(local[name][:-14], projected[name][:-14])
                np.testing.assert_array_equal(projected[name][-14:-7], changed["achieved_goal"])
                np.testing.assert_array_equal(projected[name][-7:], changed["desired_goal"])
            else:
                np.testing.assert_array_equal(local[name], projected[name])


@pytest.mark.parametrize(
    "topology",
    [
        "no_comm",
        "adjacent_chain",
        "thumb_star",
        "palm_star",
        "full_graph",
    ],
)
def test_all_topologies_advance_one_official_control_step(topology):
    with ShadowHandMARL(topology=topology) as env:
        env.reset(seed=75)
        start = env.unwrapped.data.time
        env.step(env.action_space.sample())
        assert env.unwrapped.data.time - start == pytest.approx(0.04)
        assert env.unwrapped.model.opt.timestep == 0.002
        assert env.unwrapped.n_substeps == 20


@pytest.mark.parametrize("finger", ["ff", "mf", "rf", "lf"])
def test_lock_matches_neutral_finger_command(finger):
    with (
        ShadowHandMARL(fault_mode=f"lock_finger:{finger}", evaluation=True) as locked,
        ShadowHandMARL() as reference,
    ):
        locked.reset(seed=56)
        reference.reset(seed=56)
        locked.action_space.seed(13)
        for _ in range(20):
            command = locked.action_space.sample()
            original = command[finger].copy()
            neutral = {**command, finger: np.zeros_like(original)}
            actual, reward, term, trunc, info = locked.step(command)
            expected, other_reward, other_term, other_trunc, other_info = reference.step(neutral)
            for name in AGENTS:
                np.testing.assert_array_equal(actual[name], expected[name])
                assert np.isfinite(actual[name]).all()
            np.testing.assert_array_equal(command[finger], original)
            assert (reward, term, trunc, info) == (
                other_reward,
                other_term,
                other_trunc,
                other_info,
            )


@pytest.mark.parametrize("mode", ["touch_noise:thumb:1.5", "touch_dropout:thumb", "none"])
def test_tactile_faults_only_change_observed_touch(mode):
    mask = mode == "none"
    with (
        ShadowHandMARL(mask_touch=mask, fault_mode=mode, evaluation=True) as env,
        ShadowHandMARL() as reference,
    ):
        a, _ = env.reset(seed=20)
        b, _ = reference.reset(seed=20)
        first = a["thumb"].copy()
        env.action_space.seed(37)
        saw_difference = False
        for _ in range(25):
            for name in AGENTS:
                if name != "thumb" and not mask:
                    np.testing.assert_array_equal(a[name], b[name])
                    continue
                touch = env.hand_spec.nodes[name].local_touch_slice
                np.testing.assert_array_equal(a[name][: touch.start], b[name][: touch.start])
                np.testing.assert_array_equal(a[name][touch.stop :], b[name][touch.stop :])
                saw_difference |= np.any(a[name][touch] != b[name][touch])
                if mask or mode.startswith("touch_dropout:"):
                    assert np.count_nonzero(a[name][touch]) == 0
                assert np.isfinite(a[name]).all()
            command = env.action_space.sample()
            a, *actual = env.step(command)
            b, *expected = reference.step(command)
            assert actual == expected
        assert saw_difference
        again, _ = env.reset(seed=20)
        np.testing.assert_array_equal(again["thumb"], first)


@pytest.mark.parametrize(
    "mode",
    [
        "lock_finger:palm_wrist",
        "touch_dropout:missing",
        "touch_noise:ff:-1",
        "touch_noise:ff:nan",
    ],
)
def test_reject_invalid_faults(mode):
    with pytest.raises(ValueError):
        ShadowHandMARL(fault_mode=mode, evaluation=True)


def test_reject_training_fault():
    with pytest.raises(ValueError, match="evaluation"):
        ShadowHandMARL(fault_mode="touch_dropout:mf")
