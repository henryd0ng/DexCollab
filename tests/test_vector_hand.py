"""A forked hand must reproduce each independent native simulator exactly."""

from contextlib import ExitStack, closing

import gymnasium as gym
import numpy as np

from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.vector import vector_env


def test_forked_shadow_workers_match_independent_native_episodes():
    env_id = ShadowHandSpec.load().env_ids["BlockRotateZ"]["sparse"]
    with ExitStack() as stack:
        count = 2
        vector = stack.enter_context(closing(vector_env(env_id, count)))
        refs = [stack.enter_context(gym.make(env_id)) for _ in range(count)]
        rng = np.random.default_rng(94)
        for seed in (882, 991):
            obs, _ = vector.reset(seed=seed)
            for i, env in enumerate(refs):
                native, _ = env.reset(seed=seed + i)
                for key, value in native.items():
                    np.testing.assert_array_equal(obs[key][i], value)
            for _ in range(refs[0].spec.max_episode_steps):
                actions = rng.uniform(-1, 1, size=(count, 20)).astype(np.float32)
                obs, reward, term, trunc, info = vector.step(actions)
                for i, env in enumerate(refs):
                    native, r, t, end, details = env.step(actions[i])
                    for key, value in native.items():
                        np.testing.assert_array_equal(obs[key][i], value)
                    assert (reward[i], term[i], trunc[i], info["is_success"][i]) == (
                        r,
                        t,
                        end,
                        details["is_success"],
                    )
