"""Measure SAC updates and single-hand deterministic execution on a fixed real HER batch."""

import hashlib
import json
import time
from contextlib import closing
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from train_shadow import rollout

from dexcollab.algos.replay_buffer import HERReplayBuffer
from dexcollab.algos.sac_her import SACLearner
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.monolithic import goal_features

FORWARD_REPEATS = 1000


def real_batch(env_id, spec, seed, size, k):
    episodes = 4
    with (
        gym.make(env_id) as native,
        closing(
            gym.vector.SyncVectorEnv(
                [partial(gym.make, env_id)] * episodes, autoreset_mode="Disabled"
            )
        ) as env,
    ):
        horizon = native.spec.max_episode_steps
        replay = HERReplayBuffer(
            episodes * horizon,
            horizon,
            spec.observation_dim,
            spec.goal_dim,
            spec.action_dim,
            native.unwrapped.compute_reward,
            seed=seed,
            k=k,
        )
        replay.add_episodes(*rollout(env, None, horizon, np.random.default_rng(seed), seed, True))
        return replay.sample(size), len(replay)


def benchmark(device, batch, config, architecture):
    seed = config["seed"]
    torch.manual_seed(seed)
    data = {k: torch.as_tensor(v, device=device) for k, v in batch.items()}
    algo = config["algo"]
    learner = SACLearner(
        obs_dim=goal_features(data["obs"], data["achieved"], data["goal"]).shape[-1],
        action_dim=data["action"].shape[-1],
        actor_hidden=architecture["actor_hidden_dims"],
        critic_hidden=architecture["critic_hidden_dims"],
        gamma=algo["gamma"],
        tau=algo["tau"],
        init_alpha=algo["init_alpha"],
        actor_lr=algo["actor_lr"],
        critic_lr=algo["critic_lr"],
        alpha_lr=algo["alpha_lr"],
        device=device,
    )
    learner.update_normalizer(data["obs"], data["achieved"], data["goal"])

    def synchronize():
        if device == "cuda":
            torch.cuda.synchronize()

    with torch.inference_mode():
        args = [data[k][:1] for k in ("obs", "achieved", "goal")]

        def forward():
            return learner.actor(learner.normalizer(goal_features(*args)))

        for _ in range(50):
            forward()
        synchronize()
        start = time.perf_counter()
        for _ in range(FORWARD_REPEATS):
            forward()
            synchronize()  # Response latency, including host dispatch and completion.
        latency_ms = (time.perf_counter() - start) * 1000 / FORWARD_REPEATS

    for _ in range(8):
        learner.update(data)
    synchronize()
    start = time.perf_counter()
    for _ in range(64):
        metrics = learner.update(data)
    synchronize()
    seconds = time.perf_counter() - start
    if not all(torch.isfinite(v).item() for v in metrics.values()):
        raise RuntimeError(f"Nonfinite learner update in {device} benchmark")
    linear = [m for m in learner.actor.trunk if isinstance(m, torch.nn.Linear)] + [learner.actor.mu]
    actor_info = {
        "parameters": sum(p.numel() for p in learner.actor.parameters()),
        "deterministic_dense_flops": sum(2 * m.in_features * m.out_features for m in linear),
        "stochastic_dense_flops": sum(
            2 * m.in_features * m.out_features for m in linear + [learner.actor.log_std]
        ),
    }
    return {
        "device": device,
        "model": torch.cuda.get_device_name(0) if device == "cuda" else cpu_name(),
        "cuda_graph_updates": learner.use_cuda_graph,
        "timed_update_seconds": seconds,
        "updates_per_second": 64 / seconds,
        "mean_forward_ms": latency_ms,
    }, actor_info


def cpu_name():
    return next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )


def main():
    config = yaml.safe_load(Path("configs/exp_route_b.yaml").read_text())
    spec = ShadowHandSpec.load()
    env_id = spec.env_ids["BlockRotateZ"]["sparse"]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    algo, architecture = config["algo"], config["models"]["monolithic_mlp"]
    batch, steps = real_batch(env_id, spec, config["seed"], algo["batch_size"], algo["her"]["k"])
    digest = hashlib.sha256()
    for k in sorted(batch):
        digest.update(k.encode())
        digest.update(batch[k].tobytes())
    report = {
        "seed": config["seed"],
        "env_id": env_id,
        "random_policy_interactions": steps,
        "her_k": algo["her"]["k"],
        "batch_size": algo["batch_size"],
        "batch_sha256": digest.hexdigest(),
        "architecture": architecture,
        "float32_matmul_precision": "high",
        "cpu_threads": 1,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "forward_warmup": 50,
        "forward_repeats": FORWARD_REPEATS,
        "forward_batch_size": 1,
        "forward_scope": "device-resident features, normalization, actor; wait for each action",
        "update_warmup": 8,
        "update_repeats": 64,
        "update_scope": "device-resident real batch, both critics, policy, alpha, target update",
        "flop_convention": "two FLOPs per dense multiply-add, excluding preprocessing and nonlinearities",
        "measurements": [],
    }
    for device in ("cpu", "cuda"):
        measurements, actor = benchmark(device, batch, config, architecture)
        report["actor"] = actor
        report["measurements"].append(measurements)
    content = json.dumps(report, indent=2) + "\n"
    Path("results/logs/b2_device_profile.json").write_text(content)
    print(content)


if __name__ == "__main__":
    main()
