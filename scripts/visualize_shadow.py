"""Interactive 3D viewer and MP4 recorder for trained Route B Shadow Hand checkpoints."""

import argparse
import os
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import torch

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_marl import ShadowHandFault
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec

CKPT_DIR = Path("results/checkpoints")
TASKS = ("block", "egg")
MODELS = ("monolithic_mlp", "full_graph", "palm_star", "thumb_star", "adjacent_chain", "no_comm")
REGIMES = ("shared", "hub_only")


def resolve_checkpoint(args):
    if args.ckpt is not None:
        path = Path(args.ckpt)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    prefix = "b3" if args.task == "block" else "b4"
    touch_tag = "masked" if args.masked else "touch"
    name = f"{prefix}_{args.task}_{args.regime}_{touch_tag}_{args.model}_s{args.seed}.pt"
    path = CKPT_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\nRun with --list to see available checkpoints."
        )
    return path


def list_checkpoints():
    if not CKPT_DIR.exists():
        print("No checkpoints directory found.")
        return
    files = sorted(p.name for p in CKPT_DIR.glob("b[234]_*.pt"))
    if not files:
        print("No Route B checkpoints found in results/checkpoints/.")
        return
    print(f"Found {len(files)} Route B checkpoints in {CKPT_DIR}:")
    for f in files:
        print(f"  {f}")


def make_env(env_id, render_mode, fault_mode, width, height):
    kwargs = {"render_mode": render_mode}
    if render_mode == "rgb_array":
        kwargs.update(width=width, height=height)
    env = gym.make(env_id, **kwargs)
    if fault_mode != "none":
        env = ShadowHandFault(env, ShadowHandSpec.load(), fault_mode)
    return env


def run_visualization(args):
    ckpt_path = resolve_checkpoint(args)
    mode = args.mode
    if mode == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        mode = "human" if has_display else "record"

    if mode == "record":
        os.environ.setdefault("MUJOCO_GL", "egl")

    torch.set_num_threads(1)
    policy, meta = load_actor_checkpoint(ckpt_path, device="cpu")
    env_id = meta["env_id"]
    print(f"Loaded: {ckpt_path.name} ({env_id}) | mode={mode} | fault={args.fault}")

    if mode == "human":
        with make_env(env_id, "human", args.fault, args.width, args.height) as env:
            for ep in range(args.episodes):
                seed = args.first_seed + ep
                obs, _ = env.reset(seed=seed)
                for _ in range(env.spec.max_episode_steps):
                    act = policy.act(
                        obs["observation"][None],
                        obs["achieved_goal"][None],
                        obs["desired_goal"][None],
                        deterministic=True,
                    )[0]
                    obs, _, term, trunc, info = env.step(act)
                    time.sleep(0.04 / args.speed)
                    if term or trunc:
                        break
                print(
                    f"  Episode {ep + 1}/{args.episodes} (seed={seed}): "
                    f"is_success={bool(info['is_success'])}"
                )
        return

    out_path = Path(args.output or f"results/demo_{ckpt_path.stem}.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = round(25 * args.speed)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{args.width}x{args.height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        with make_env(env_id, "rgb_array", args.fault, args.width, args.height) as env:
            for ep in range(args.episodes):
                seed = args.first_seed + ep
                obs, _ = env.reset(seed=seed)
                for _ in range(env.spec.max_episode_steps):
                    proc.stdin.write(env.render().tobytes())
                    act = policy.act(
                        obs["observation"][None],
                        obs["achieved_goal"][None],
                        obs["desired_goal"][None],
                        deterministic=True,
                    )[0]
                    obs, _, term, trunc, info = env.step(act)
                    if term or trunc:
                        break
                print(
                    f"  Episode {ep + 1}/{args.episodes} (seed={seed}): "
                    f"is_success={bool(info['is_success'])}"
                )
    finally:
        proc.stdin.close()
        proc.wait()
    print(f"Saved video: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available checkpoints and exit")
    parser.add_argument("--ckpt", type=str, default=None, help="Direct path to a .pt checkpoint")
    parser.add_argument("--task", choices=TASKS, default="block")
    parser.add_argument("--model", choices=MODELS, default="thumb_star")
    parser.add_argument("--regime", choices=REGIMES, default="shared")
    parser.add_argument("--masked", action="store_true", help="Use touch-masked checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fault", type=str, default="none", help="Optional fault_mode")
    parser.add_argument("--mode", choices=("auto", "human", "record"), default="auto")
    parser.add_argument("--output", type=str, default=None, help="Output MP4 path in record mode")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=540_000_000)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=600)
    args = parser.parse_args()
    if args.list:
        list_checkpoints()
        return
    run_visualization(args)


if __name__ == "__main__":
    main()
