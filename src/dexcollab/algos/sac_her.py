"""Soft actor-critic updates for batches sampled from the GoalEnv HER replay buffer."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from dexcollab.models.monolithic import MonolithicActor, RunningMeanStd, TwinQCritic, goal_features


def soft_bellman_target(reward, terminated, gamma, next_q1, next_q2, alpha, next_logp):
    """TimeLimit truncation retains the final-state bootstrap in this continuing task."""
    soft_value = torch.minimum(next_q1, next_q2) - alpha * next_logp
    return reward + gamma * (1 - terminated) * soft_value


class SACLearner:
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
    ):
        if init_alpha <= 0 or not 0 <= gamma <= 1 or not 0 < tau <= 1:
            raise ValueError("Check the initial temperature, discount and target smoothing")
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.target_entropy = (
            -float(action_dim) if target_entropy is None else float(target_entropy)
        )
        self.actor = MonolithicActor(obs_dim, action_dim, actor_hidden).to(self.device)
        self.critic = TwinQCritic(obs_dim, action_dim, critic_hidden).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.normalizer = RunningMeanStd(obs_dim).to(self.device)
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

    def _tensor(self, value):
        return torch.as_tensor(value).to(self.device, dtype=torch.float32, non_blocking=True)

    @torch.no_grad()
    def update_normalizer(self, obs, achieved, goal):
        inputs = goal_features(self._tensor(obs), self._tensor(achieved), self._tensor(goal))
        self.normalizer.update(inputs.reshape(-1, inputs.shape[-1]))

    @torch.no_grad()
    def act(self, obs, achieved, goal, deterministic=False):
        inputs = goal_features(self._tensor(obs), self._tensor(achieved), self._tensor(goal))
        state = self.normalizer(inputs)
        action = self.actor(state) if deterministic else self.actor.sample(state)[0]
        return action.cpu().numpy()

    def _update(self, b):
        state = self.normalizer(goal_features(b["obs"], b["achieved"], b["goal"]))
        with torch.no_grad():
            next_state = self.normalizer(
                goal_features(b["next_obs"], b["next_achieved"], b["goal"])
            )
            alpha = self.log_alpha.exp()
            next_action, next_logp = self.actor.sample(next_state)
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
        action, logp = self.actor.sample(state)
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
