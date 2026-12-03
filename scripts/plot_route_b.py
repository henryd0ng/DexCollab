"""Render five report figures from logged Route B outcomes and a fixed-seed native rollout."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import gymnasium as gym
import numpy as np
import torch
from PIL import Image

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.topology import adjacency_matrix
from dexcollab.utils.plotting import (
    contact_figure,
    fault_figure,
    geometry_figure,
    hand_figure,
    pareto_figure,
    save_figure,
    style,
)

LOGS = Path("results/logs")


def load(filename):
    return json.loads((LOGS / filename).read_text())


def capture(block):
    """Run one preselected Palm-Star policy/seed and retain every 25th official step."""
    seed = 540_000_000
    run = next(
        r
        for r in block["runs"]
        if (r["model"], r["seed"], r["obs_regime"], r["mask_touch"])
        == ("palm_star", block["seeds"][0], "shared", False)
    )
    checkpoint = Path(run["checkpoint"])
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != run["checkpoint_sha256"]:
        raise ValueError("Rollout checkpoint does not match matrix evidence")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    policy, meta = load_actor_checkpoint(checkpoint, device="cpu")
    spec = ShadowHandSpec.load()
    frames, rows = [], []
    with gym.make(meta["env_id"], render_mode="rgb_array", width=800, height=600) as env:
        obs, _ = env.reset(seed=seed)
        spec.verify_live(env)
        hz = 1 / env.unwrapped.dt
        horizon = env.spec.max_episode_steps
        if hz != 25 or horizon != 100:
            raise ValueError("Rollout must use the same native 25 Hz and 100-step horizon")
        for step in range(horizon + 1):
            if step % 25 == 0:
                frame = env.render()
                if frame.dtype != np.uint8 or frame.shape != (600, 800, 3) or frame.std() < 1:
                    raise ValueError("Invalid native RGB render")
                frames.append(frame.copy())
                rows.append(
                    {
                        "step": step,
                        "sim_seconds_since_reset": step / hz,
                        "achieved_goal": obs["achieved_goal"].tolist(),
                        "desired_goal": obs["desired_goal"].tolist(),
                        "pixel_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                    }
                )
            if step == horizon:
                break
            action = policy.act(
                obs["observation"][None],
                obs["achieved_goal"][None],
                obs["desired_goal"][None],
                deterministic=True,
            )[0]
            obs, _, term, truncated, info = env.step(action)
            if term or bool(truncated) != (step + 1 == horizon):
                raise RuntimeError("Rollout ended outside the official time limit")
        final_success = bool(info["is_success"])
        model = env.unwrapped.model
        floor_geom = model.geom("floor0").id
        object_geoms = set(np.flatnonzero(model.geom_bodyid == model.body("object").id))
        floor_contact = any(
            con.efc_address >= 0
            and (
                (con.geom1 == floor_geom and con.geom2 in object_geoms)
                or (con.geom2 == floor_geom and con.geom1 in object_geoms)
            )
            for con in env.unwrapped.data.contact
        )
    frame_path = LOGS / "b4_rollout_frames.png"
    Image.fromarray(np.concatenate(frames, axis=1)).save(frame_path)
    row = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "model": run["model"],
        "training_seed": run["seed"],
        "rollout_seed": seed,
        "env_id": meta["env_id"],
        "deterministic": True,
        "policy_device": "cpu",
        "control_hz": hz,
        "horizon": horizon,
        "official_final_success": final_success,
        "final_object_floor_contact": floor_contact,
        "frame_shape": list(frames[0].shape),
        "frames": rows,
        "image": str(frame_path),
        "image_sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
        "versions": meta["versions"],
        "render_backend": os.environ["MUJOCO_GL"],
        "node_order": list(spec.nodes),
        "adjacency": adjacency_matrix(run["model"]).astype(int).tolist(),
        "node_dims": {
            name: {"actuators": len(node.action_indices), "touch": len(node.touch_indices)}
            for name, node in spec.nodes.items()
        },
    }
    (LOGS / "b4_rollout.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6))
    )
    parser.add_argument("--capture", action="store_true", help="regenerate the logged MuJoCo strip")
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    numbers = set(args.figures)
    block = load("b3_metrics.json")
    style()
    if 1 in numbers:
        evidence = LOGS / "b4_rollout.json"
        if args.capture or not evidence.exists():
            capture(block)
        rollout = load(evidence.name)
        if rollout["checkpoint_sha256"] not in {r["checkpoint_sha256"] for r in block["runs"]}:
            raise ValueError("Logged rollout checkpoint is absent from the Block matrix")
        path = Path(rollout["image"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != rollout["image_sha256"]:
            raise ValueError("Rollout image hash mismatch")
        with Image.open(path) as img:
            frames = np.split(np.asarray(img), len(rollout["frames"]), axis=1)
        if any(
            hashlib.sha256(im.tobytes()).hexdigest() != f["pixel_sha256"]
            for im, f in zip(frames, rollout["frames"], strict=True)
        ):
            raise ValueError("Rollout frame order or pixel content differs from the source")
        save_figure(hand_figure(rollout, frames), args.output_dir, "fig1_hand_topology_and_rollout")
    if 2 in numbers:
        save_figure(pareto_figure(block), args.output_dir, "fig2_topology_pareto")
    if 3 in numbers or 4 in numbers:
        theory = load("b4_theory.json")
        matrix_hash = hashlib.sha256((LOGS / "b3_matrix.json").read_bytes()).hexdigest()
        if theory["source_manifest_sha256"] != matrix_hash:
            raise ValueError("Theory measurements do not belong to the logged Block matrix")

    if 3 in numbers:
        save_figure(contact_figure(block, theory), args.output_dir, "fig3_implicit_contact_channel")
    if 4 in numbers:
        fault = load("b4_fault_tolerance.json")
        if fault["protocol"]["manifest_sha256"] != matrix_hash:
            raise ValueError("Fault results do not belong to the logged Block matrix")
        save_figure(fault_figure(block, fault, theory), args.output_dir, "fig4_fault_tolerance")
    if 5 in numbers:
        egg = load("b4_egg_metrics.json")
        if (
            egg["task"] != "EggRotate"
            or block["task"] != "BlockRotateZ"
            or (egg["seeds"], egg["steps_per_run"], egg["protocol"])
            != (block["seeds"], block["steps_per_run"], block["protocol"])
        ):
            raise ValueError("Geometry comparison requires matched official tasks and protocols")
        save_figure(geometry_figure(block, egg), args.output_dir, "fig5_cross_geometry_egg")


if __name__ == "__main__":
    main()
