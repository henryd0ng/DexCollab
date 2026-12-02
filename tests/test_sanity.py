"""Hardware and registered Shadow Hand smoke tests on the project host."""

import importlib
import sys

import numpy as np
import pytest

from dexcollab.utils.hardware import DEPENDENCIES, cuda_matmul_check, render_check


def test_isolated_python_environment():
    assert sys.prefix != sys.base_prefix


@pytest.mark.parametrize("module", DEPENDENCIES)
def test_runtime_dependency_import(module):
    assert importlib.import_module(module) is not None


def test_cuda_matmul_matches_cpu():
    report = cuda_matmul_check()
    assert report["finite"]
    assert report["relative_frobenius_error"] < 1e-5
    assert report["elapsed_ms"] > 0


def test_mujoco_offscreen_render():
    report = render_check()
    assert report["backend"] in {"egl", "osmesa"}
    assert report["shape"] == [120, 160, 3]
    assert report["pixel_std"] > 1


def test_official_shadow_touch_control_and_render():
    import gymnasium as gym
    import gymnasium_robotics
    import mujoco

    gym.register_envs(gymnasium_robotics)
    with gym.make(
        "HandManipulateBlockRotateZ_ContinuousTouchSensors-v1",
        render_mode="rgb_array",
        width=160,
        height=120,
    ) as env:
        env.reset(seed=42)
        hand = env.unwrapped
        assert hand.touch_get_obs == "sensordata"
        assert hand.model.nu == 20
        touch_ids = hand._touch_sensor_id
        assert len(touch_ids) == 92
        assert set(touch_ids) == {
            i for i in range(hand.model.nsensor) if hand.model.sensor(i).name.startswith("robot0:TS_")
        }
        assert np.all(hand.model.sensor_type[touch_ids] == int(mujoco.mjtSensor.mjSENS_TOUCH))
        assert hand.model.opt.timestep == pytest.approx(0.002)
        assert hand.n_substeps == 20

        start = hand.data.time
        obs, _, _, _, info = env.step(np.zeros(env.action_space.shape, env.action_space.dtype))
        assert hand.data.time - start == pytest.approx(1 / 25)
        assert env.observation_space.contains(obs)
        assert "is_success" in info
        assert obs["observation"].shape == (153,)
        assert obs["achieved_goal"].shape == obs["desired_goal"].shape == (7,)
        np.testing.assert_array_equal(
            obs["observation"][-92:], hand.data.sensordata[hand.model.sensor_adr[touch_ids]]
        )

        frame = env.render()
        assert frame.shape == (120, 160, 3)
        assert frame.dtype == np.uint8
        assert frame.std() > 1
