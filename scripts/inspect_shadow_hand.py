"""Inspect the registered Shadow Hand and time complete 25 Hz control transitions."""
import argparse
import json
import os
import platform
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import gymnasium as gym
import numpy as np
from PIL import Image

from dexcollab.envs.inspect_model import discover_registry, inspect_model


def benchmark(env_id, kind, count, steps, warmup, seed):
    if kind == "single":
        env = gym.make(env_id)
    else:
        constructor = {"sync": gym.vector.SyncVectorEnv, "async": gym.vector.AsyncVectorEnv}[kind]
        env = constructor([partial(gym.make, env_id)] * count, autoreset_mode="SameStep")
    try:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        for phase_steps in [warmup, steps]:
            start = time.perf_counter()
            for _ in range(phase_steps):
                _, _, terminal, truncated, _ = env.step(env.action_space.sample())
                if kind == "single" and (terminal or truncated):
                    env.reset()
            elapsed = time.perf_counter() - start
        return {"kind": kind, "num_envs": count, "transitions": count * steps,
                "seconds": elapsed, "fps": count * steps / elapsed}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300, help="timed vector calls per setting")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1:
        parser.error("--steps and --warmup must be positive")
    registry = discover_registry()
    env_id = registry["continuous_touch_ids"]["BlockRotateZ"]["sparse"]
    env = gym.make(env_id, render_mode="rgb_array", width=640, height=480)
    try:
        env.reset(seed=args.seed)
        report = inspect_model(env)
        rgb = env.render()
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or rgb.std() < 1:
            raise RuntimeError("Official renderer returned an invalid image")
        preview = Path("results/figures/b0_shadow_hand_preview.png")
        preview.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(preview)
    finally:
        env.close()
    versions = {name: version(name) for name in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")}
    report.update(registry, env_id=env_id, versions=versions, seed=args.seed,
                  platform=platform.platform(), render_backend=os.environ["MUJOCO_GL"],
                  preview=str(preview), benchmark_warmup=args.warmup, benchmark=[])
    for kind, count in [("single", 1), ("sync", 8), ("async", 8), ("sync", 16), ("async", 16)]:
        row = benchmark(env_id, kind, count, args.steps, args.warmup, args.seed)
        print(row, flush=True)
        report["benchmark"].append(row)
    path = Path("results/logs/b0_shadow_hand_spec.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
