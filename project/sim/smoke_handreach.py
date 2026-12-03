"""Smoke test: HandReachDense + finger partition. Needs mujoco/gymnasium/gymnasium-robotics (network install pending)."""
import os
import sys
import time

try:
    import mujoco  # noqa: F401
    import gymnasium as gym
    import gymnasium_robotics as gr
except ImportError as e:
    print("Missing package: %s\nInstall first (see ../environment.md):\n  pip install mujoco gymnasium gymnasium-robotics" % e)
    sys.exit(1)

import numpy as np
from finger_partition import PARTITION_6, indices_from_names

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sim")
os.makedirs(OUT, exist_ok=True)
gym.register_envs(gr)

env = None
for v in ("v3", "v2", "v1"):
    try:
        env = gym.make("HandReachDense-" + v, render_mode="rgb_array")
        print("using HandReachDense-" + v)
        break
    except Exception as ex:  # noqa: BLE001
        print("HandReachDense-%s unavailable: %s" % (v, str(ex)[:100]))
if env is None:
    sys.exit(1)

m = env.unwrapped.model
names = [m.actuator(i).name for i in range(m.nu)]
print("action_space:", env.action_space)
print("actuators:", names)
idx = indices_from_names(names, PARTITION_6)
for a, ix in idx.items():
    print("  %-7s dof=%d idx=%s" % (a, len(ix), ix))
assert sum(len(v) for v in idx.values()) == 20

obs, _ = env.reset(seed=0)
frames, t0, steps = [], time.time(), 200
for t in range(steps):
    obs, r, term, trunc, _ = env.step(env.action_space.sample())
    if t % 2 == 0 and len(frames) < 100:
        try:
            frames.append(env.render())
        except Exception as ex:  # noqa: BLE001
            print("render failed, skipping:", str(ex)[:100])
            frames = []
            break
    if term or trunc:
        env.reset()
print("FPS (incl. render): %.1f" % (steps / (time.time() - t0)))
if frames:
    import imageio
    imageio.imwrite(os.path.join(OUT, "handreach.png"), frames[0])
    imageio.mimsave(os.path.join(OUT, "handreach.gif"), frames, fps=20)
    print("saved png/gif to", OUT)
