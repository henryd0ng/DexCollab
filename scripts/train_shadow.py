"""Train and evaluate SAC+HER policies on native Shadow Hand transitions."""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack, closing
from importlib.metadata import version
from math import gcd
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from dexcollab.algos.evaluation import check_end, evaluate
from dexcollab.algos.replay_buffer import HERReplayBuffer
from dexcollab.algos.sac_her import (
    SACLearner,
    build_actor,
    load_distillation_teacher,
    mono_mask_indices,
)
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.envs.vector import vector_env


def settings():
    with open("configs/exp_route_b.yaml") as f:
        config = yaml.safe_load(f)
    train, algo = config["training"], config["algo"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["monolithic", *config["matrix"]["models"], "jacobian_mst",
                 "jacobian_mst_block", "jacobian_mst_egg"],
        default="monolithic",
    )
    parser.add_argument("--obs-regime", choices=["shared", "hub_only"], default="shared")
    parser.add_argument("--mask-touch", action="store_true")
    parser.add_argument("--msg-spectral-norm", action="store_true")
    parser.add_argument("--teacher-ckpt", help="Frozen same-seed 1M Phase 1 monolithic teacher")
    parser.add_argument("--distill-coef", type=float, default=None,
                        help="KL per-action mean coefficient; defaults to 0.1 with teacher, else 0")
    parser.add_argument("--distill-end-steps", type=int, default=500_000)
    parser.add_argument(
        "--fixed-budget",
        action="store_true",
        help="Evaluate the final checkpoint at exactly --steps.",
    )
    parser.add_argument(
        "--task",
        choices=["BlockRotateZ", "EggRotate", "BlockRotateParallel"],
        default="BlockRotateZ",
    )
    parser.add_argument("--reward", choices=["sparse", "dense"], default="sparse")
    parser.add_argument("--seed", type=int, default=train["b2_seed"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=train["total_env_steps"])
    parser.add_argument("--num-envs", type=int, default=train["num_envs"])
    parser.add_argument("--eval-interval", type=int, default=train["eval_interval_steps"])
    parser.add_argument("--eval-episodes", type=int, default=train["eval_episodes"])
    parser.add_argument("--final-episodes", type=int, default=train["final_eval_episodes"])
    parser.add_argument("--utd", type=float, default=algo["updates_per_step"])
    parser.add_argument("--init-alpha", type=float, default=algo["init_alpha"])
    parser.add_argument("--batch-size", type=int, default=algo["batch_size"])
    parser.add_argument(
        "--validation-target",
        type=float,
        default=train["validation_target"],
        help="validation success rate for two consecutive checks before holdout",
    )
    parser.add_argument("--run-name", help="unique log and checkpoint basename")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="extend a finished run with its matching replay and optimizer state",
    )
    args = parser.parse_args()
    if args.model == "jacobian_mst":
        if args.task not in ("BlockRotateZ", "EggRotate"):
            parser.error("The calibrated MST supports BlockRotateZ and EggRotate only")
        args.model = "jacobian_mst_block" if args.task == "BlockRotateZ" else "jacobian_mst_egg"
    calibrated_task = {"jacobian_mst_block": "BlockRotateZ", "jacobian_mst_egg": "EggRotate"}
    if args.model in calibrated_task and args.task != calibrated_task[args.model]:
        parser.error("Calibrated topology task differs from requested environment")
    if args.distill_coef is None:
        args.distill_coef = 0.1 if args.teacher_ckpt else 0.0
    if not np.isfinite(args.distill_coef) or args.distill_coef < 0 or args.distill_end_steps <= 0:
        parser.error("Distillation coefficient must be nonnegative and end steps positive")
    if args.distill_coef and not args.teacher_ckpt:
        parser.error("--distill-coef requires --teacher-ckpt")
    if args.teacher_ckpt and (args.obs_regime != "shared" or args.mask_touch):
        parser.error("T2 distillation uses healthy shared goals and native touch")
    if args.msg_spectral_norm and args.model in ("monolithic", "monolithic_mlp"):
        parser.error("Message spectral normalization requires a graph actor")
    if args.model in ("monolithic", "monolithic_mlp") and args.obs_regime != "shared":
        parser.error("The centralized monolithic policy uses the shared regime")
    if args.fixed_budget and args.resume:
        parser.error("Fixed-budget matrix jobs start from scratch")
    if not train["b2_success_gate"] <= args.validation_target <= 1:
        parser.error("Validation target must lie between the B2 success gate and 1")
    if min(args.eval_episodes, args.final_episodes) < 50:
        parser.error("Deterministic evaluations require at least 50 episodes")
    if (
        min(
            args.steps,
            args.num_envs,
            args.eval_interval,
            args.utd,
            args.init_alpha,
            args.batch_size,
        )
        <= 0
    ):
        parser.error("Training budgets and optimizer settings must be positive")
    return args, config



def rollout(env, learner, horizon, rng, seed, random_policy):
    obs, _ = env.reset(seed=seed)
    n = env.num_envs
    observations = np.empty((n, horizon + 1, obs["observation"].shape[-1]), np.float32)
    achieved = np.empty((n, horizon + 1, obs["achieved_goal"].shape[-1]), np.float64)
    desired = np.empty((n, horizon, obs["desired_goal"].shape[-1]), np.float64)
    actions = np.empty((n, horizon, *env.single_action_space.shape), np.float32)
    terminals = np.empty((n, horizon), bool)
    observations[:, 0], achieved[:, 0] = obs["observation"], obs["achieved_goal"]
    for t in range(horizon):
        desired[:, t] = obs["desired_goal"]
        if random_policy:
            action = rng.uniform(-1, 1, size=actions[:, t].shape).astype(np.float32)
        else:
            action = learner.act(obs["observation"], obs["achieved_goal"], obs["desired_goal"])
        obs, _, term, trunc, _ = env.step(action)
        check_end(term, trunc, t == horizon - 1)
        actions[:, t], terminals[:, t] = action, term
        observations[:, t + 1], achieved[:, t + 1] = obs["observation"], obs["achieved_goal"]
    return observations, achieved, desired, actions, terminals


def append_log(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print({k: v for k, v in record.items() if k != "episode_final_success"}, flush=True)


def main():
    start = time.monotonic()
    args, config = settings()
    algo, training = config["algo"], config["training"]
    run = args.run_name or f"b2_{args.task}_{args.reward}_seed{args.seed}"
    if Path(run).name != run:
        raise ValueError("--run-name must be a basename")
    path = Path("results/logs") / (run + ".jsonl")
    checkpoint = Path("results/checkpoints") / (run + ".pt")
    replay_path = checkpoint.with_suffix(".replay.npz")
    if not args.resume and (path.exists() or checkpoint.exists()):
        raise FileExistsError(f"Existing run {run}, choose a fresh --run-name")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    spec = ShadowHandSpec.load()
    env_id = spec.env_ids[args.task][args.reward]
    monolithic = args.model in ("monolithic", "monolithic_mlp")
    arch = dict(config["models"]["monolithic_mlp" if monolithic else "graph_policy"])
    if args.msg_spectral_norm:
        arch["msg_spectral_norm"] = True
    teacher = None
    if args.teacher_ckpt:
        teacher = load_distillation_teacher(
            args.teacher_ckpt, seed=args.seed, task=args.task,
            device=args.device, reward=args.reward,
        )
    with ExitStack() as stack:
        native = stack.enter_context(gym.make(env_id))
        native.reset(seed=args.seed)
        spec.verify_live(native)
        horizon = native.spec.max_episode_steps
        cycle = horizon * args.num_envs
        if args.steps % cycle:
            raise ValueError(f"Budget must be divisible by {cycle} (complete parallel episodes)")
        env = stack.enter_context(closing(vector_env(env_id, args.num_envs)))
        n_eval = gcd(gcd(args.eval_episodes, args.final_episodes), 10)
        valid = stack.enter_context(closing(vector_env(env_id, n_eval)))
        actor = build_actor(spec, args.model, arch, args.obs_regime, args.mask_touch)
        if not monolithic and actor.topology_edges is not None:
            arch["topology_edges"] = actor.topology_edges
        learner = SACLearner(
            obs_dim=spec.observation_dim + spec.goal_dim + 4,
            action_dim=spec.action_dim,
            actor=actor,
            mono_mask=mono_mask_indices(spec, args.model, args.mask_touch),
            capture_actions=not monolithic,
            critic_hidden=arch["critic_hidden_dims"],
            gamma=algo["gamma"],
            tau=algo["tau"],
            actor_lr=algo["actor_lr"],
            critic_lr=algo["critic_lr"],
            alpha_lr=algo["alpha_lr"],
            init_alpha=args.init_alpha,
            device=args.device,
            teacher=teacher,
            distill_coef=args.distill_coef,
            distill_end_steps=args.distill_end_steps,
        )
        replay = HERReplayBuffer(
            algo["buffer_size"],
            horizon,
            spec.observation_dim,
            spec.goal_dim,
            spec.action_dim,
            native.unwrapped.compute_reward,
            args.seed,
            k=algo["her"]["k"],
        )
        if monolithic:
            linear = [m for m in learner.actor.modules() if isinstance(m, torch.nn.Linear)]
            counts = {
                "stochastic_flops": sum(2 * m.in_features * m.out_features for m in linear),
                "deterministic_flops": sum(
                    2 * m.in_features * m.out_features
                    for m in linear
                    if m is not learner.actor.log_std
                ),
                "communication_scalars": 0,
            }
        else:
            counts = learner.actor.compute_counts()
        metadata = {
            "event": "config",
            "args": vars(args),
            "algo": {
                **algo,
                "updates_per_step": args.utd,
                "init_alpha": args.init_alpha,
                "batch_size": args.batch_size,
            },
            "architecture": arch,
            "env_id": env_id,
            "horizon": horizon,
            "hz": 1 / native.unwrapped.dt,
            "gate": training["b2_success_gate"],
            "device_name": torch.cuda.get_device_name(args.device)
            if str(args.device).startswith("cuda")
            else "CPU",
            "versions": {
                k: version(k) for k in ("gymnasium", "gymnasium-robotics", "mujoco", "torch")
            },
            "actor_parameters": sum(p.numel() for p in learner.actor.parameters()),
            "actor_dense_flops_stochastic": counts["stochastic_flops"],
            "actor_dense_flops_deterministic": counts["deterministic_flops"],
            "flop_convention": "Two FLOPs per dense multiply-add; excludes bias and activations.",
            "matmul_precision": torch.get_float32_matmul_precision(),
            "communication_scalars_per_step": counts["communication_scalars"],
            "evaluation": "deterministic final-step is_success",
        }
        if teacher is not None or args.msg_spectral_norm or args.model.startswith("jacobian_mst"):
            reused_steps = teacher.checkpoint_info["steps"] if teacher is not None else 0
            topology_design_steps = 3_000_000 if args.model.startswith("jacobian_mst") else 0
            metadata["distillation"] = {
                "enabled": teacher is not None and args.distill_coef > 0,
                "teacher": teacher.checkpoint_info if teacher is not None else None,
                "coefficient": args.distill_coef,
                "end_steps": args.distill_end_steps,
                "reduction": "mean over batch and 20 action coordinates (joint KL divided by 20)",
                "schedule": "coef * max(0, 1 - collected_student_env_steps / end_steps)",
                "log_std_clip": [-5.0, 2.0],
                "training_distribution": "student healthy HER replay; frozen teacher normalizer",
            }
            metadata["sample_budget"] = {
                "student_training_steps": args.steps,
                "reused_teacher_training_steps": reused_steps,
                "total_teacher_plus_student_steps": args.steps + reused_steps,
                "topology_design_inherited_teacher_steps": topology_design_steps,
                "topology_design_budget_note": (
                    "Inherited 3-seed task-specific teacher design cost; may overlap the reused "
                    "seed-42 teacher, so do not add it twice. No new design environment steps."
                ),
                "fault_training_steps": 0,
            }
        steps = updates = eval_steps = streak = holdout_round = 0
        eval_seed = 1_000_000 + args.seed * 1000
        if args.resume:
            records = [json.loads(line) for line in path.read_text().splitlines()]
            last = records[-1]
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            original = saved["config"]
            for key, value in metadata.items():
                if key != "args" and original[key] != value:
                    raise ValueError(f"Resume mismatch for {key}")
            previous_defaults = {
                "validation_target": training["b2_success_gate"],
                "obs_regime": "shared",
                "mask_touch": False,
                "fixed_budget": False,
                "teacher_ckpt": None,
                "distill_coef": 0.0,
                "distill_end_steps": 500_000,
                "msg_spectral_norm": False,
            }
            for key in vars(args).keys() - {"steps", "resume"}:
                if vars(args)[key] != original["args"].get(key, previous_defaults.get(key)):
                    raise ValueError(f"Resume argument mismatch for {key}")
            recorded_budget = original["args"]["steps"]
            finished = last["event"] == "holdout" and (
                last["gate_passed"] or last["steps"] == recorded_budget
            )
            if not finished or last["steps"] != saved["steps"]:
                raise ValueError("Continuation requires a finished run and matching checkpoint")
            steps, updates, eval_steps = last["steps"], last["updates"], last["eval_steps"]
            if args.steps <= steps:
                raise ValueError("--steps must extend the previous budget")
            replay.load(replay_path)
            if len(replay) != min(replay.capacity, steps):
                raise ValueError("Replay does not match the checkpoint interaction count")
            learner.load_state_dict(saved["learner"])
            rng.bit_generator.state = saved["collector_rng"]
            holdout_round = sum(r["event"] == "holdout" for r in records)
            for row in reversed([r for r in records if r["event"] == "validation"]):
                if row["success_rate"] < args.validation_target:
                    break
                streak += 1
            start -= last["elapsed_s"]
            append_log(path, {"event": "resume", "steps": steps, "new_budget": args.steps})
        else:
            append_log(path, metadata)
            progress = evaluate(valid, learner, horizon, args.eval_episodes, eval_seed)
            eval_steps += horizon * args.eval_episodes
            append_log(
                path,
                dict(event="validation", steps=0, elapsed_s=time.monotonic() - start, **progress),
            )
        next_eval = (steps // args.eval_interval + 1) * args.eval_interval
        while steps < args.steps:
            trajectory = rollout(
                env,
                learner,
                horizon,
                rng,
                args.seed + steps // horizon,
                random_policy=steps < algo["learning_starts"],
            )
            if not all(np.isfinite(field).all() for field in trajectory[:-1]):
                raise FloatingPointError(f"Nonfinite rollout at {steps} interactions")
            replay.add_episodes(*trajectory)
            steps += cycle
            learner.set_env_steps(steps)
            # Include future-relabeled quaternion components when fitting the feature scale.
            norm = replay.sample(cycle)
            learner.update_normalizer(norm["obs"], norm["achieved"], norm["goal"])
            metrics = {}
            if steps >= algo["learning_starts"]:
                count = int(steps * args.utd) - int((steps - cycle) * args.utd)
                sums = {}
                for _ in range(count):
                    metrics = learner.update(replay.sample(args.batch_size))
                    for k, v in metrics.items():
                        sums[k] = sums.get(k, 0) + v
                if count:
                    keys = list(sums)
                    values = torch.stack([sums[k].reshape(()) / count for k in keys]).cpu().tolist()
                    metrics = dict(zip(keys, values, strict=True))
                    if not np.isfinite(values).all():
                        raise FloatingPointError(f"Nonfinite SAC update at {steps} interactions")
                updates += count
            if steps < next_eval and steps != args.steps:
                continue
            next_eval = (steps // args.eval_interval + 1) * args.eval_interval
            progress = evaluate(valid, learner, horizon, args.eval_episodes, eval_seed)
            eval_steps += horizon * args.eval_episodes
            append_log(
                path,
                dict(
                    event="validation",
                    steps=steps,
                    updates=updates,
                    metrics=metrics,
                    elapsed_s=time.monotonic() - start,
                    **progress,
                ),
            )
            # Atomic replacement leaves the previous completed checkpoint usable during saves.
            temp = checkpoint.with_suffix(".tmp.pt")
            torch.save(
                {
                    "learner": learner.state_dict(),
                    "collector_rng": rng.bit_generator.state,
                    "config": metadata,
                    "steps": steps,
                    "updates": updates,
                },
                temp,
            )
            os.replace(temp, checkpoint)
            streak = streak + 1 if progress["success_rate"] >= args.validation_target else 0
            if (not args.fixed_budget and streak >= 2) or steps == args.steps:
                holdout_seed = 100_000_000 + args.seed * 10000 + holdout_round * args.final_episodes
                final = evaluate(valid, learner, horizon, args.final_episodes, holdout_seed)
                holdout_round += 1
                eval_steps += horizon * args.final_episodes
                passed = streak >= 2 and final["success_rate"] >= training["b2_success_gate"]
                if args.fixed_budget:
                    sample = checkpoint.with_suffix(".trajectories.npz")
                    with sample.with_suffix(".tmp.npz").open("wb") as stream:
                        names = ("observations", "achieved", "desired", "actions", "terminated")
                        np.savez_compressed(
                            stream,
                            **{key: arr[-16:] for key, arr in zip(names, trajectory, strict=True)},
                        )
                    os.replace(sample.with_suffix(".tmp.npz"), sample)
                elif passed or steps == args.steps:
                    replay.save(replay_path)
                with checkpoint.open("rb") as stream:
                    digest = hashlib.sha256()
                    while chunk := stream.read(1 << 20):
                        digest.update(chunk)
                append_log(
                    path,
                    dict(
                        event="holdout",
                        steps=steps,
                        updates=updates,
                        eval_steps=eval_steps,
                        gate_passed=passed,
                        checkpoint_sha256=digest.hexdigest(),
                        elapsed_s=time.monotonic() - start,
                        **final,
                    ),
                )
                if passed and not args.fixed_budget:
                    break


if __name__ == "__main__":
    main()
