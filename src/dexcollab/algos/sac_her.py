"""Soft actor-critic updates for batches sampled from the GoalEnv HER replay buffer."""

import copy
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.models.critic import TwinQCritic
from dexcollab.models.monolithic import MonolithicActor, RunningMeanStd, goal_features


def soft_bellman_target(reward, terminated, gamma, next_q1, next_q2, alpha, next_logp):
    """TimeLimit truncation retains the final-state bootstrap in this continuing task."""
    soft_value = torch.minimum(next_q1, next_q2) - alpha * next_logp
    return reward + gamma * (1 - terminated) * soft_value


def gaussian_kl_teacher_student(teacher_mean, teacher_log_std, student_mean, student_log_std):
    """Exact KL(teacher || student), averaged over the batch and action coordinates.

    The joint independent-action KL is the action sum; this returns that value
    divided by action width (20 for Shadow Hand). Both scales use the same native
    actor clipping range. Teacher quantities are constants even if supplied with
    requires_grad=True by a caller.
    """
    teacher_mean = teacher_mean.detach()
    teacher_log_std = teacher_log_std.detach().clamp(-5.0, 2.0)
    student_log_std = student_log_std.clamp(-5.0, 2.0)
    variance_ratio = (2 * (teacher_log_std - student_log_std)).exp()
    mean_term = (teacher_mean - student_mean).square() * (-2 * student_log_std).exp()
    return (student_log_std - teacher_log_std + 0.5 * (variance_ratio + mean_term - 1)).mean()


def distillation_weight(steps, coefficient, end_steps):
    """Linear schedule in collected student environment interactions, not updates."""
    if steps < 0 or not math.isfinite(coefficient) or coefficient < 0 or end_steps <= 0:
        raise ValueError("Distillation needs nonnegative steps/coefficient and a positive end")
    return coefficient * max(0.0, 1.0 - steps / end_steps)


def build_actor(spec, model, architecture, obs_regime="shared", mask_touch=False):
    if model in ("monolithic", "monolithic_mlp"):
        return MonolithicActor(
            spec.observation_dim + spec.goal_dim + 4,
            spec.action_dim,
            architecture["actor_hidden_dims"],
        )
    from dexcollab.models.graph_policy import GraphActor

    options = {k: v for k, v in architecture.items() if k != "critic_hidden_dims"}
    return GraphActor(spec, model, obs_regime=obs_regime, mask_touch=mask_touch, **options)


class ActorPolicy:
    """Actor-only execution on normalized, per-coordinate observation features."""

    def __init__(self, actor, obs_dim, device, mono_mask=None, capture_actions=False):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.normalizer = RunningMeanStd(obs_dim).to(self.device)
        self._touch_mask = None
        if mono_mask is not None:
            self._touch_mask = torch.zeros(obs_dim, device=self.device, dtype=torch.bool)
            self._touch_mask[mono_mask] = True
        self._capture_actions = capture_actions and self.device.type == "cuda"
        self._action_graphs = {}
        self._action_warmups = {}

    def _tensor(self, value):
        return torch.as_tensor(value).to(self.device, dtype=torch.float32, non_blocking=True)

    def actor_state(self, state):
        return state if self._touch_mask is None else state.masked_fill(self._touch_mask, 0)

    @torch.no_grad()
    def act(self, obs, achieved, goal, deterministic=False):
        inputs = tuple(self._tensor(x) for x in (obs, achieved, goal))

        def forward(args):
            state = self.actor_state(self.normalizer(goal_features(*args)))
            return self.actor(state) if deterministic else self.actor.sample(state)[0]

        key = (deterministic, inputs[0].shape)
        if self._capture_actions and self._action_warmups.get(key, 0) >= 3:
            if key not in self._action_graphs:
                static = tuple(t.clone() for t in inputs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.device(self.device), torch.cuda.graph(graph):
                    action = forward(static)
                self._action_graphs[key] = (graph, static, action)
            graph, static, action = self._action_graphs[key]
            for dst, src in zip(static, inputs, strict=True):
                dst.copy_(src)
            graph.replay()
        else:
            action = forward(inputs)
            if self._capture_actions:
                self._action_warmups[key] = self._action_warmups.get(key, 0) + 1
        return action.cpu().numpy()


def mono_mask_indices(spec, model, mask_touch):
    if mask_touch and model in ("monolithic", "monolithic_mlp"):
        return [idx for node in spec.nodes.values() for idx in node.touch_indices]
    return None


def load_actor_checkpoint(path, device="cpu", *, expected_progress=None):
    """Load deployment modules without constructing a critic, optimizer or replay."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if expected_progress is not None and (saved["steps"], saved["updates"]) != expected_progress:
        raise ValueError("Checkpoint step or update count differs from the recorded run")
    meta = saved["config"]
    spec = ShadowHandSpec.load()
    args = meta["args"]
    model, regime = args["model"], args.get("obs_regime", "shared")
    mask_touch = args.get("mask_touch", False)
    actor = build_actor(spec, model, meta["architecture"], regime, mask_touch)
    policy = ActorPolicy(
        actor,
        spec.observation_dim + spec.goal_dim + 4,
        device,
        mono_mask_indices(spec, model, mask_touch),
        capture_actions=True,
    )
    for key in ("actor", "normalizer"):
        module = getattr(policy, key)
        module.load_state_dict(saved["learner"][key])
        module.eval().requires_grad_(False)
    return policy, meta


def load_distillation_teacher(path, *, seed, task, device="cpu", reward="sparse"):
    """Load only a completed, healthy, same-task/same-seed Phase 1 centralized teacher."""
    path = Path(path)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["config"]
    args = meta["args"]
    if args["seed"] != seed:
        raise ValueError("Distillation teacher seed differs from student seed")
    if args["task"] != task or args.get("reward", "sparse") != reward:
        raise ValueError("Distillation teacher task/reward differs from student")
    if (
        args["model"] not in ("monolithic", "monolithic_mlp")
        or args.get("obs_regime", "shared") != "shared"
        or args.get("mask_touch", False)
        or args.get("fault_mode", "none") != "none"
        or saved["steps"] != 1_000_000
        or meta["hz"] != 25.0
    ):
        raise ValueError("Teacher must be a healthy shared/native 1M-step monolithic at 25 Hz")
    # Constructing a frozen teacher must not change the student's initialization RNG stream.
    with torch.random.fork_rng(devices=[]):
        teacher, _ = load_actor_checkpoint(path, device=device)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Teacher checkpoint changed while loading")
    teacher.checkpoint_info = {
        "checkpoint": str(path),
        "checkpoint_sha256": checksum,
        "steps": saved["steps"],
        "updates": saved["updates"],
        "seed": seed,
        "task": task,
        "reward": reward,
        "hz": meta["hz"],
        "source": "Reused frozen Phase 1 healthy training checkpoint; no evaluation labels",
    }
    return teacher


class SACLearner(ActorPolicy):
    _metrics = ("critic_loss", "actor_loss", "alpha_loss", "alpha", "q_mean", "entropy")
    _fields = (
        "obs",
        "next_obs",
        "goal",
        "achieved",
        "next_achieved",
        "action",
        "reward",
        "terminated",
    )

    def __init__(
        self,
        obs_dim=164,
        action_dim=20,
        actor_hidden=(256, 256, 256),
        critic_hidden=(256, 256, 256),
        gamma=0.98,
        tau=0.005,
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        init_alpha=0.05,
        device="cpu",
        target_entropy=None,
        cuda_graph=True,
        actor=None,
        mono_mask=None,
        capture_actions=False,
        teacher=None,
        distill_coef=0.0,
        distill_end_steps=500_000,
    ):
        if init_alpha <= 0 or not 0 <= gamma <= 1 or not 0 < tau <= 1:
            raise ValueError("Check the initial temperature, discount and target smoothing")
        if actor is None:
            actor = MonolithicActor(obs_dim, action_dim, actor_hidden)
        super().__init__(actor, obs_dim, device, mono_mask, capture_actions)
        self.gamma, self.tau = gamma, tau
        self.target_entropy = (
            -float(action_dim) if target_entropy is None else float(target_entropy)
        )
        self.critic = TwinQCritic(obs_dim, action_dim, critic_hidden).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha), device=self.device))
        self.use_cuda_graph = cuda_graph and self.device.type == "cuda"
        adam_options = (
            {"fused": True, "capturable": self.use_cuda_graph} if self.device.type == "cuda" else {}
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr, **adam_options
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr, **adam_options
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr, **adam_options)
        self.num_updates = 0
        self._graph = None
        self._warmup_updates = 0
        if teacher is None and distill_coef != 0:
            raise ValueError("A positive distillation coefficient requires a frozen teacher")
        distillation_weight(0, distill_coef, distill_end_steps)
        self.teacher = teacher
        if teacher is not None:
            if teacher.device != self.device:
                raise ValueError("Teacher and student must use the same training device")
            teacher.actor.eval().requires_grad_(False)
            teacher.normalizer.eval().requires_grad_(False)
            self._metrics = self._metrics + (
                "distill_kl", "distill_weight", "distill_weighted_kl", "sac_actor_loss"
            )
        self.distill_coef, self.distill_end_steps = distill_coef, distill_end_steps
        self.env_steps = 0
        self.distill_weight = torch.tensor(distill_coef, device=self.device)
        self._distill_active = teacher is not None and distill_coef > 0

    @torch.no_grad()
    def set_env_steps(self, steps):
        """Update the capture-safe weight and switch permanently to pure SAC after cutoff."""
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("Environment steps must be a nonnegative integer")
        weight = distillation_weight(steps, self.distill_coef, self.distill_end_steps)
        active = self.teacher is not None and weight > 0
        if active != self._distill_active:
            # Rebuild the captured update without any teacher computation after annealing.
            self._graph = None
            self._warmup_updates = 0
        self.env_steps = steps
        self.distill_weight.fill_(weight)
        self._distill_active = active

    def distillation_loss(self, raw_features, student_state=None):
        """Teacher uses its own frozen normalizer on the exact same student/HER sample."""
        if self.teacher is None:
            raise ValueError("Distillation loss requires a teacher")
        with torch.no_grad():
            teacher_state = self.teacher.actor_state(self.teacher.normalizer(raw_features))
            teacher_mean, teacher_log_std = self.teacher.actor.distribution(teacher_state)
        if student_state is None:
            student_state = self.normalizer(raw_features)
        student_mean, student_log_std = self.actor.distribution(self.actor_state(student_state))
        return gaussian_kl_teacher_student(
            teacher_mean, teacher_log_std, student_mean, student_log_std
        )

    @torch.no_grad()
    def _project_messages(self):
        if getattr(self.actor, "msg_spectral_norm", False):
            self.actor.project_messages_()

    @torch.no_grad()
    def update_normalizer(self, obs, achieved, goal):
        inputs = goal_features(self._tensor(obs), self._tensor(achieved), self._tensor(goal))
        self.normalizer.update(inputs.reshape(-1, inputs.shape[-1]))

    def _update(self, b):
        state = self.normalizer(goal_features(b["obs"], b["achieved"], b["goal"]))
        with torch.no_grad():
            next_state = self.normalizer(
                goal_features(b["next_obs"], b["next_achieved"], b["goal"])
            )
            alpha = self.log_alpha.exp()
            next_action, next_logp = self.actor.sample(self.actor_state(next_state))
            next_q1, next_q2 = self.target_critic(next_state, next_action)
            target = soft_bellman_target(
                b["reward"], b["terminated"], self.gamma, next_q1, next_q2, alpha, next_logp
            )

        q1, q2 = self.critic(state, b["action"])
        critic_loss = 0.5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        action, logp = self.actor.sample(self.actor_state(state))
        policy_q1, policy_q2 = self.critic(state, action)
        actor_loss = (alpha * logp - torch.minimum(policy_q1, policy_q2)).mean()
        sac_actor_loss = actor_loss
        if self.teacher is not None:
            kl = torch.zeros((), device=self.device)
            if self._distill_active:
                kl = self.distillation_loss(
                    goal_features(b["obs"], b["achieved"], b["goal"]), student_state=state
                )
                actor_loss = actor_loss + self.distill_weight * kl
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target_critic.parameters()), list(self.critic.parameters()), self.tau
            )
            stats = (critic_loss, actor_loss, alpha_loss, alpha, q1.mean(), -logp.mean())
            if self.teacher is not None:
                stats += (kl, self.distill_weight, self.distill_weight * kl, sac_actor_loss)
            return torch.stack(stats)

    def update(self, batch):
        """One gradient step. Returned scalar tensors can be logged together asynchronously."""
        if (
            batch["reward"].shape != (len(batch["obs"]), 1)
            or batch["terminated"].shape != batch["reward"].shape
        ):
            raise ValueError("reward and terminated must be (batch_size, 1)")
        if self._graph is not None and batch["obs"].shape == self._static["obs"].shape:
            for key in self._fields:
                self._static[key].copy_(torch.as_tensor(batch[key]), non_blocking=True)
            self._graph.replay()
            stats = self._static_stats.clone()
        else:
            packed = {key: self._tensor(batch[key]) for key in self._fields}
            if self.use_cuda_graph and self._warmup_updates >= 3 and self._graph is None:
                # Keep input addresses fixed for each replay. A short batch can run eagerly.
                self._static = {key: value.clone() for key, value in packed.items()}
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.device(self.device), torch.cuda.graph(self._graph):
                    self._static_stats = self._update(self._static)
                self._project_messages()
                self._graph.replay()
                stats = self._static_stats.clone()
            else:
                stats = self._update(packed)
                self._warmup_updates += 1
        self._project_messages()
        self.num_updates += 1
        return dict(zip(self._metrics, stats.unbind()))

    def state_dict(self):
        """Inference, optimizer, target, normalization and RNG state for checkpointing."""
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "num_updates": self.num_updates,
            "gamma": self.gamma,
            "tau": self.tau,
            "target_entropy": self.target_entropy,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None,
        }
        if self.teacher is not None:
            state["distillation"] = {
                "coefficient": self.distill_coef,
                "end_steps": self.distill_end_steps,
                "env_steps": self.env_steps,
                "teacher": getattr(self.teacher, "checkpoint_info", None),
            }
        return state

    def load_state_dict(self, state):
        self._graph = None
        self._warmup_updates = 0
        for key in ("actor", "critic", "target_critic", "normalizer"):
            getattr(self, key).load_state_dict(state[key])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        for key in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
            optimizer = getattr(self, key)
            optimizer.load_state_dict(state[key])
            for group in optimizer.param_groups:
                group["fused"] = self.device.type == "cuda"
                group["capturable"] = self.use_cuda_graph
        self.num_updates, self.gamma, self.tau = state["num_updates"], state["gamma"], state["tau"]
        self.target_entropy = state["target_entropy"]
        if "distillation" in state:
            saved = state["distillation"]
            if (
                self.teacher is None
                or saved["coefficient"] != self.distill_coef
                or saved["end_steps"] != self.distill_end_steps
                or saved["teacher"] != getattr(self.teacher, "checkpoint_info", None)
            ):
                raise ValueError("Distillation teacher/schedule differs from saved training state")
            self.set_env_steps(saved["env_steps"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
