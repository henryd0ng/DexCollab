"""Measure T2 update throughput and initial KL/SAC gradient scales on real healthy HER data."""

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
from dexcollab.models.monolithic import goal_features
from dexcollab.utils.metrics import profile_compute

TEACHER = "results/checkpoints/b3_block_shared_touch_monolithic_mlp_s42_retry1.pt"
ARCHIVE = Path(TEACHER).with_suffix(".trajectories.npz")


def norm_of_gradients(loss, actor):
    values = torch.autograd.grad(
        loss, tuple(actor.parameters()), retain_graph=True, allow_unused=True
    )
    return float(sum(g.detach().double().square().sum() for g in values if g is not None).sqrt())


def gradient_audit(learner, batch):
    raw = goal_features(*(learner._tensor(batch[k]) for k in ("obs", "achieved", "goal")))
    state = learner.normalizer(raw)
    action, logp = learner.actor.sample(learner.actor_state(state))
    q1, q2 = learner.critic(state, action)
    q_term = -torch.minimum(q1, q2).mean()
    sac = learner.log_alpha.exp().detach() * logp.mean() + q_term
    kl = learner.distillation_loss(raw, state)
    return {
        "sac_actor_loss": float(sac.detach()),
        "negative_q_term": float(q_term.detach()),
        "kl_mean_per_action": float(kl.detach()),
        "weighted_kl": float(learner.distill_weight * kl.detach()),
        "sac_gradient_l2": norm_of_gradients(sac, learner.actor),
        "negative_q_gradient_l2": norm_of_gradients(q_term, learner.actor),
        "weighted_kl_gradient_l2": norm_of_gradients(learner.distill_weight * kl, learner.actor),
    }


def main():
    output = Path("results/logs/t2_preflight.json")
    if output.exists():
        raise FileExistsError("Preserve the existing measured preflight")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    spec = ShadowHandSpec.load()
    config = yaml.safe_load(Path("configs/exp_route_b.yaml").read_text())
    algo, architecture = config["algo"], config["models"]["graph_policy"]
    with gym.make(spec.env_ids["BlockRotateZ"]["sparse"]) as native:
        replay = HERReplayBuffer(
            1600,
            100,
            spec.observation_dim,
            spec.goal_dim,
            spec.action_dim,
            native.unwrapped.compute_reward,
            42,
            k=algo["her"]["k"],
        )
        with np.load(ARCHIVE) as data:
            replay.add_episodes(
                *(data[k] for k in ("observations", "achieved", "desired", "actions", "terminated"))
            )
        batch = replay.sample(algo["batch_size"])
    digest = hashlib.sha256()
    for key in sorted(batch):
        digest.update(key.encode())
        digest.update(batch[key].tobytes())
    report = {
        "new_environment_steps": 0,
        "weight_reuse_for_training": False,
        "healthy_archive": str(ARCHIVE),
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "her_batch_sha256": digest.hexdigest(),
        "seed": 42,
        "batch_size": algo["batch_size"],
        "warmup_updates": 8,
        "timed_updates": 64,
        "coef": 0.1,
        "end_steps": 500000,
        "cpu_threads": 1,
        "gradient_scope": "Initial and after 72 updates on fixed real healthy HER batch; "
        "diagnostic learner discarded, no fault or evaluation labels",
        "measurements": [],
    }
    for device in ("cpu", "cuda"):
        for distill, spectral in ((False, False), (True, False), (True, True)):
            # Teacher loading must not perturb the student random stream.
            teacher = load_distillation_teacher(
                TEACHER, seed=42, task="BlockRotateZ", device=device
            )
            torch.manual_seed(42)
            arch = {**architecture, "msg_spectral_norm": spectral}
            actor = build_actor(spec, "jacobian_mst_block", arch)
            learner = SACLearner(
                actor=actor,
                teacher=teacher if distill else None,
                distill_coef=0.1 if distill else 0,
                distill_end_steps=500000,
                critic_hidden=arch["critic_hidden_dims"],
                gamma=algo["gamma"],
                tau=algo["tau"],
                init_alpha=algo["init_alpha"],
                actor_lr=algo["actor_lr"],
                critic_lr=algo["critic_lr"],
                alpha_lr=algo["alpha_lr"],
                device=device,
            )
            learner.set_env_steps(10000)
            learner.update_normalizer(batch["obs"], batch["achieved"], batch["goal"])
            packed = {key: learner._tensor(value) for key, value in batch.items()}
            row = {"device": device, "distill": distill, "msg_spectral_norm": spectral}
            if distill:
                row["initial_gradient_audit"] = gradient_audit(learner, batch)
            for _ in range(8):
                learner.update(packed)
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(64):
                metrics = learner.update(packed)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            row.update(
                updates_per_second=64 / elapsed,
                timed_seconds=elapsed,
                cuda_graph_captured=learner._graph is not None,
                final_metrics={k: float(v) for k, v in metrics.items()},
            )
            if not all(np.isfinite(v) for v in row["final_metrics"].values()):
                raise FloatingPointError("Nonfinite preflight update")
            if distill:
                row["after_72_updates_gradient_audit"] = gradient_audit(learner, batch)
                learner.set_env_steps(500000)
                assert float(learner.distill_weight) == 0
                last = learner.update(packed)
                row["at_cutoff_metrics"] = {k: float(v) for k, v in last.items()}
            row["deployment_profile"] = profile_compute(
                learner.actor, torch.zeros((1, 164), device=device), repeats=1000
            )
            if spectral:
                row["message_singular_values_max"] = (
                    torch.linalg.svdvals(learner.actor.messages.weight.detach())
                    .amax(dim=-1)
                    .cpu()
                    .tolist()
                )
            report["measurements"].append(row)
            print(device, distill, spectral, row["updates_per_second"], flush=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
