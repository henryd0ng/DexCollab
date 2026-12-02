"""Exercise the replay ring with trajectories from the native continuous-touch GoalEnv."""

import gymnasium as gym
import numpy as np
import pytest

from dexcollab.algos.replay_buffer import HERReplayBuffer
from dexcollab.envs.inspect_model import discover_registry


@pytest.fixture(scope="module")
def rollouts():
    ids = discover_registry()["continuous_touch_ids"]["BlockRotateZ"]
    with gym.make(ids["sparse"]) as env:
        horizon = env.spec.max_episode_steps
        trajectories = []
        for seed in range(6):
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            observations = [obs["observation"]]
            achieved = [obs["achieved_goal"]]
            desired, actions, ends = [], [], []
            for t in range(horizon):
                desired.append(obs["desired_goal"])
                actions.append(env.action_space.sample())
                obs, _, term, trunc, _ = env.step(actions[-1])
                assert trunc == (t == horizon - 1) and not term
                observations.append(obs["observation"])
                achieved.append(obs["achieved_goal"])
                ends.append(term)
            trajectories.append((observations, achieved, desired, actions, ends))
    return tuple(np.asarray(field) for field in zip(*trajectories, strict=True))


def build_buffer(rollouts, env, capacity, k):
    observations, achieved, _, actions, _ = rollouts
    return HERReplayBuffer(
        capacity,
        actions.shape[1],
        observations.shape[2],
        achieved.shape[2],
        actions.shape[2],
        env.unwrapped.compute_reward,
        seed=101,
        k=k,
    )


@pytest.mark.parametrize("reward_type", ["sparse", "dense"])
def test_future_goals_stay_in_episode_and_use_official_next_reward(rollouts, reward_type):
    ids = discover_registry()["continuous_touch_ids"]["BlockRotateZ"]
    observations, achieved, desired, actions, terminated = rollouts
    num_eps, horizon = actions.shape[:2]
    with gym.make(ids[reward_type]) as env:
        buffer = build_buffer(rollouts, env, num_eps * horizon, k=4)
        buffer.add_episodes(*rollouts)
        batch = buffer.sample(2800)
        assert len(buffer) == num_eps * horizon
        assert all(v.dtype == np.float32 for v in batch.values())
        assert batch["reward"].shape == batch["terminated"].shape == (2800, 1)
        by_action = {
            action.tobytes(): (e, t)
            for e, traj in enumerate(actions)
            for t, action in enumerate(traj)
        }
        relabeled = 0
        relabeled_last_step = False
        for i, action in enumerate(batch["action"]):
            e, t = by_action[action.tobytes()]
            np.testing.assert_array_equal(batch["obs"][i], observations[e, t].astype("f"))
            np.testing.assert_array_equal(batch["next_obs"][i], observations[e, t + 1].astype("f"))
            np.testing.assert_array_equal(batch["achieved"][i], achieved[e, t].astype("f"))
            np.testing.assert_array_equal(batch["next_achieved"][i], achieved[e, t + 1].astype("f"))
            goal = desired[e, t]
            if not np.array_equal(batch["goal"][i], goal.astype("f")):
                relabeled += 1
                future = achieved[e, t + 1 :]
                matches = np.flatnonzero((future.astype("f") == batch["goal"][i]).all(axis=-1))
                assert len(matches) >= 1
                goal = future[matches[0]]
                relabeled_last_step |= t == horizon - 1
            expected = env.unwrapped.compute_reward(achieved[e, t + 1], goal, {})
            np.testing.assert_allclose(batch["reward"][i, 0], expected, rtol=1e-6, atol=1e-7)
            assert batch["terminated"][i, 0] == terminated[e, t]
        assert 0.75 < relabeled / len(batch["action"]) < 0.85
        assert relabeled_last_step


def test_wrap_and_shape_validation_preserve_only_complete_episodes(rollouts):
    ids = discover_registry()["continuous_touch_ids"]["BlockRotateZ"]
    _, _, desired, actions, _ = rollouts
    horizon = actions.shape[1]
    with gym.make(ids["sparse"]) as env:
        buffer = build_buffer(rollouts, env, 2 * horizon + 1, k=0)
        with pytest.raises(ValueError):
            buffer.sample(1)
        buffer.add_episodes(*(x[:1] for x in rollouts))
        # The oversized insertion wraps a ring already containing one episode.
        buffer.add_episodes(*(x[1:] for x in rollouts))
        with pytest.raises(ValueError):
            buffer.add_episodes(*rollouts[:-1], np.ones_like(rollouts[-1]))
        with pytest.raises(ValueError):
            buffer.add_episodes(rollouts[0][:, :-1], *rollouts[1:])
        assert len(buffer) == 2 * horizon
        batch = buffer.sample(4000)
        actual = {a.tobytes() for a in batch["action"]}
        newest = {a.tobytes() for row in actions[-2:] for a in row}
        assert actual == newest
        assert all(np.any(np.all(desired[-2:, 0].astype("f") == g, axis=-1)) for g in batch["goal"])
        # TimeLimit is a truncation on the official task; every sampled target bootstraps.
        assert not batch["terminated"].any()


def test_fixed_horizon_terminal_mask_survives_her(rollouts):
    ids = discover_registry()["continuous_touch_ids"]["BlockRotateZ"]
    with gym.make(ids["sparse"]) as env:
        _, horizon = rollouts[-1].shape
        buffer = build_buffer(rollouts, env, horizon, k=4)
        # Exercise the true MDP termination flag independently of the TimeLimit.
        ends = rollouts[-1][:1].copy()
        ends[:, -1] = True
        buffer.add_episodes(*(x[:1] for x in rollouts[:-1]), ends[..., None])
        batch = buffer.sample(1500)
        is_last = np.all(batch["action"] == rollouts[3][0, -1], axis=-1)
        assert is_last.any() and not is_last.all()
        np.testing.assert_array_equal(batch["terminated"][:, 0], is_last)


@pytest.mark.parametrize("episodes_before_save", [1, 4])
def test_checkpoint_reproduces_draws_and_next_eviction(tmp_path, rollouts, episodes_before_save):
    ids = discover_registry()["continuous_touch_ids"]["BlockRotateZ"]
    horizon = rollouts[-1].shape[1]
    path = tmp_path / "train.replay"
    with gym.make(ids["sparse"]) as env:
        first = build_buffer(rollouts, env, 3 * horizon, k=4)
        first.add_episodes(*(a[:episodes_before_save] for a in rollouts))
        first.sample(17)
        first.save(path)
        with np.load(path, allow_pickle=False) as archive:
            assert len(archive["observations"]) == min(episodes_before_save, 3)
        with pytest.raises(ValueError, match="configuration"):
            build_buffer(rollouts, env, 5 * horizon, k=4).load(path)
        restored = build_buffer(rollouts, env, 3 * horizon, k=4)
        restored.load(path)
        assert len(restored) == len(first)
        for index in (5, 4, 3):
            samples = []
            for replay in (first, restored):
                samples.append(replay.sample(200))
                replay.add_episodes(*(a[index : index + 1] for a in rollouts))
            for key in samples[0]:
                np.testing.assert_array_equal(samples[0][key], samples[1][key])
