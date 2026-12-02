"""Check the B0 partition against every native continuous-touch task selected in B0."""
import gymnasium as gym
import numpy as np
import pytest

from dexcollab.envs.shadow_hand_spec import ShadowHandSpec


@pytest.mark.parametrize("task", ["BlockRotateZ", "EggRotate", "BlockRotateParallel"])
@pytest.mark.parametrize("reward", ["sparse", "dense"])
def test_official_sensor_readings_and_actuator_order(task, reward):
    spec = ShadowHandSpec.load()
    with gym.make(spec.env_ids[task][reward]) as env:
        env.reset(seed=143)
        spec.verify_live(env)
        env.action_space.seed(144)
        native_action = env.action_space.sample()
        local_actions = {
            name: native_action[list(node.action_indices)] for name, node in spec.nodes.items()
        }
        np.testing.assert_array_equal(spec.assemble_actions(local_actions), native_action)
        obs, *_ = env.step(native_action)
        local = spec.local_observations(obs, obs_regime="shared")
        for name, node_obs in local.items():
            node = spec.nodes[name]
            data = env.unwrapped.data
            model = env.unwrapped.model
            joint_ids = list(node.joint_ids)
            sensor_ids = list(node.sensor_ids)
            expected = np.concatenate([
                data.qpos[model.jnt_qposadr[joint_ids]],
                data.qvel[model.jnt_dofadr[joint_ids]],
                data.sensordata[model.sensor_adr[sensor_ids]],
                obs["achieved_goal"], obs["desired_goal"],
            ])
            np.testing.assert_array_equal(node_obs, expected)
