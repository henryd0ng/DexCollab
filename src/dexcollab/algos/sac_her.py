"""Soft actor-critic updates for batches sampled from the GoalEnv HER replay buffer."""

import copy
import math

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
            return torch.stack(
                (critic_loss, actor_loss, alpha_loss, alpha, q1.mean(), -logp.mean())
            )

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
                self._graph.replay()
                stats = self._static_stats.clone()
            else:
                stats = self._update(packed)
                self._warmup_updates += 1
        self.num_updates += 1
        return dict(zip(self._metrics, stats.unbind()))

    def state_dict(self):
        """Inference, optimizer, target, normalization and RNG state for checkpointing."""
        return {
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
        torch.set_rng_state(state["torch_rng"].cpu())
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
