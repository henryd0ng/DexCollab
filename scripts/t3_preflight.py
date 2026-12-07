"""Benchmark the unchanged T3 distilled learner on an archived healthy HER batch."""

import hashlib
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from dexcollab.algos.replay_buffer import HERReplayBuffer
from dexcollab.algos.sac_her import SACLearner, build_actor, load_distillation_teacher
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec


def main():
    output = Path("results/logs/t3_preflight.json")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    config = yaml.safe_load(Path("configs/exp_route_b.yaml").read_text())
    spec = ShadowHandSpec.load()
    manifest = json.loads(Path("results/logs/b3_matrix.json").read_text())
    source = next(
        r
        for r in manifest["runs"]
        if r["model"] == "monolithic_mlp"
        and r["seed"] == 42
        and r["obs_regime"] == "shared"
        and not r["mask_touch"]
    )
    archive = Path(source["trajectories"])
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == source["trajectories_sha256"]
    algo, arch = config["algo"], config["models"]["graph_policy"]
    with gym.make(spec.env_ids["BlockRotateZ"]["sparse"]) as native:
        replay = HERReplayBuffer(
            1600, 100, 153, 7, 20, native.unwrapped.compute_reward, seed=42, k=algo["her"]["k"]
        )
        with np.load(archive) as data:
            replay.add_episodes(
                *(data[k] for k in ("observations", "achieved", "desired", "actions", "terminated"))
            )
        batch = replay.sample(algo["batch_size"])
    checksum = hashlib.sha256()
    for key in sorted(batch):
        checksum.update(key.encode())
        checksum.update(batch[key].tobytes())
    report = {
        "new_environment_steps": 0,
        "reused_for_student_training": False,
        "archive": str(archive),
        "archive_sha256": source["trajectories_sha256"],
        "batch_sha256": checksum.hexdigest(),
        "batch_size": algo["batch_size"],
        "warmup_updates": 8,
        "timed_updates": 64,
        "cpu_threads": 1,
        "teacher_seed": 42,
        "student_initialization_seed": 42,
        "measurements": [],
        "scope": "Device-resident real healthy HER batch; "
        "unchanged T2 learner, KL0.1 at step10000, no spectral constraint; learners discarded",
    }
    for device in ("cpu", "cuda"):
        for model in ("palm_star", "full_graph"):
            teacher = load_distillation_teacher(
                source["checkpoint"], seed=42, task="BlockRotateZ", device=device
            )
            torch.manual_seed(42)
            learner = SACLearner(
                actor=build_actor(spec, model, arch),
                critic_hidden=arch["critic_hidden_dims"],
                device=device,
                teacher=teacher,
                distill_coef=0.1,
                distill_end_steps=500000,
                gamma=algo["gamma"],
                tau=algo["tau"],
                init_alpha=algo["init_alpha"],
                actor_lr=algo["actor_lr"],
                critic_lr=algo["critic_lr"],
                alpha_lr=algo["alpha_lr"],
            )
            learner.set_env_steps(10000)
            learner.update_normalizer(batch["obs"], batch["achieved"], batch["goal"])
            data = {key: learner._tensor(value) for key, value in batch.items()}
            for _ in range(8):
                learner.update(data)
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(64):
                metrics = learner.update(data)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            values = {key: float(value) for key, value in metrics.items()}
            assert all(np.isfinite(v) for v in values.values())
            report["measurements"].append(
                {
                    "device": device,
                    "model": model,
                    "updates_per_second": 64 / seconds,
                    "timed_seconds": seconds,
                    "cuda_graph": learner._graph is not None,
                    "final_metrics": values,
                }
            )
            print(device, model, 64 / seconds, flush=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
