"""Check the worker interface used by B4 stress tests against native Shadow Hand controls."""

from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np

from dexcollab.envs.shadow_hand_marl import ShadowHandFault
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.vector import vector_env


def test_paired_fault_switches_in_live_workers_reproduce_native_signals():
    spec = ShadowHandSpec.load()
    env_id = spec.env_ids["BlockRotateZ"]["sparse"]
    factory = partial(ShadowHandFault, hand_spec=spec, evaluation=True)
    node = spec.nodes["ff"]
    indices = list(node.touch_indices)
    commands = np.random.default_rng(19).uniform(-1, 1, size=(2, 20)).astype(np.float32)
    with closing(vector_env(env_id, 2, wrapper=factory)) as batch, gym.make(env_id) as native:
        for mode in (
            "touch_noise:ff:1.0",
            "touch_noise:ff:2.0",
            "touch_dropout:ff",
            "lock_finger:ff",
            "none",
        ):
            batch.call("set_fault_mode", mode)
            obs, _ = batch.reset(seed=501)
            ref, _ = native.reset(seed=501)
            rng = np.random.default_rng(np.random.SeedSequence(501).spawn(1)[0])
            for t in range(4):
                expected = ref["observation"].copy()
                if mode.startswith("touch_noise:"):
                    expected[indices] += rng.normal(0, float(mode.rsplit(":", 1)[1]), len(indices))
                elif mode.startswith("touch_dropout:"):
                    expected[indices] = 0
                np.testing.assert_array_equal(obs["observation"][0], expected)
                for key in ("desired_goal", "achieved_goal"):
                    np.testing.assert_array_equal(obs[key][0], ref[key])
                obs, rewards, *_ = batch.step(commands)
                command = commands[0].copy()
                if mode.startswith("lock_finger:"):
                    command[list(node.action_indices)] = 0
                ref, reward, *_ = native.step(command)
                assert rewards[0] == reward
