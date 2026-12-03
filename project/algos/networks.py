"""Neural architectures for Shadow Hand RL:
- RunningMeanStd (online observation normalization)
- CentralActorCritic (central_big 3x256, central_small param-matched)
- HeteroNetworkActorCritic (per-finger heterogeneous MLPs + anatomical/full/gated CMDP comm + CTDE critic)
  Supports 6agent, 5agent (Little+Wrist merged), and share_3f (Index/Middle/Ring weight sharing + 3-dim ID).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from sim.finger_partition import in_neighbors, directed_edges


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def make_mlp(in_dim: int, hidden: int, out_dim: int, num_layers: int = 2, out_std: float = 0.01) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = in_dim
    for _ in range(num_layers):
        layers.append(layer_init(nn.Linear(d, hidden)))
        layers.append(nn.Tanh())
        d = hidden
    layers.append(layer_init(nn.Linear(d, out_dim), std=out_std))
    return nn.Sequential(*layers)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class RunningMeanStd(nn.Module):
    """Online running mean/var normalizer saved in state_dict for evaluation & adaptation."""

    def __init__(self, shape: int, clip: float = 10.0, eps: float = 1e-8):
        super().__init__()
        self.clip = clip
        self.eps = eps
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.clamp(out, -self.clip, self.clip)


class CentralActorCritic(nn.Module):
    """Centralized policy taking full global_state -> 20D action."""

    def __init__(self, global_dim: int, act_dim: int = 20, actor_hidden: int = 256, actor_layers: int = 3,
                 critic_hidden: int = 256):
        super().__init__()
        self.is_central = True
        self.use_gate = False
        self.global_dim = global_dim
        self.act_dim = act_dim
        self.actor = make_mlp(global_dim, actor_hidden, act_dim, num_layers=actor_layers, out_std=0.01)
        self.log_std = nn.Parameter(-0.5 * torch.ones(act_dim))
        self.critic = make_mlp(global_dim, critic_hidden, 1, num_layers=3, out_std=1.0)
        self.obs_rms = RunningMeanStd(global_dim)

    def actor_params_per_agent(self) -> List[int]:
        return [count_params(self.actor) + self.log_std.numel()]

    def msg_capacity(self) -> int:
        return 0

    def get_value(self, global_s: torch.Tensor) -> torch.Tensor:
        return self.critic(self.obs_rms.normalize(global_s))  # (B, 1)

    def get_action_and_value(
        self,
        global_s: torch.Tensor,
        local_obs: List[torch.Tensor],
        action: Optional[torch.Tensor] = None,
        gate_action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        s_norm = self.obs_rms.normalize(global_s)
        mean = self.actor(s_norm)
        std = self.log_std.clamp(-3.0, 0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        lp_all = dist.log_prob(action)          # (B, 20)
        ent_all = dist.entropy()                # (B, 20)
        val = self.critic(s_norm)               # (B, 1)
        return {
            "action": action,
            "logp_per_act": lp_all,
            "entropy": ent_all.mean(dim=-1, keepdim=True),
            "value": val,
            "comm_cost": torch.zeros(global_s.shape[0], device=global_s.device),
            "gate_action": None,
            "gate_logp": None,
            "gate_entropy": None,
            "gate_probs": None,
        }


class HeteroNetworkActorCritic(nn.Module):
    """Heterogeneous per-finger small MLPs with optional anatomical/full/gated CMDP communication
    and a centralized CTDE critic (3x256, identical capacity to CentralActorCritic).
    """

    def __init__(
        self,
        global_dim: int,
        agent_names: List[str],
        local_obs_dims: List[int],
        act_dims: List[int],
        act_idx_t: List[torch.Tensor],
        topo: str = "none",
        partition: str = "6agent",
        k_msg: int = 4,
        hidden: int = 64,
        use_gate: bool = False,
        share_3f: bool = False,
        critic_out_dim: int = 1,
        critic_hidden: int = 256,
    ):
        super().__init__()
        self.is_central = False
        self.agent_names = agent_names
        self.N = len(agent_names)
        self.local_obs_dims = local_obs_dims
        self.act_dims = act_dims
        self.act_idx_t = act_idx_t
        self.topo = topo
        self.partition = partition
        self.k_msg = k_msg if topo != "none" else 0
        self.use_gate = bool(use_gate and self.k_msg > 0)
        self.share_3f = bool(share_3f and partition == "6agent")

        self.nb = in_neighbors(topo, partition) if partition != "7agent_lp" else __import__("sim.pick_place_env", fromlist=["in_neighbors_lp"]).in_neighbors_lp(topo)
        self.edges: List[Tuple[int, int]] = directed_edges(topo, partition) if partition != "7agent_lp" else __import__("sim.pick_place_env", fromlist=["directed_edges_lp"]).directed_edges_lp(topo)
        self.num_edges = len(self.edges)
        self.edge_index_map = {e: idx for idx, e in enumerate(self.edges)}
        self.total_act_dim = sum(act_dims)

        # Running normalizers: one global (for critic) + one per agent (for local actor/enc/gate)
        self.global_rms = RunningMeanStd(global_dim)
        self.local_rms = nn.ModuleList([RunningMeanStd(d) for d in local_obs_dims])

        # Message encoders: sender j -> k-dim message from o_j (small residual init std=0.05 to prevent early noise flooding)
        self.senders = sorted({j for j, _ in self.edges}) if self.k_msg > 0 else []
        self.encoders = nn.ModuleDict()
        for j in self.senders:
            self.encoders[str(j)] = nn.Sequential(
                layer_init(nn.Linear(local_obs_dims[j], self.k_msg), std=0.05),
                nn.Tanh(),
            )

        # Per-sender outgoing edge gates: sender j decides which outgoing edges (j -> i) to activate
        self.out_edges_by_sender: Dict[int, List[int]] = {j: [] for j in self.senders}
        for e_idx, (j, _) in enumerate(self.edges):
            self.out_edges_by_sender[j].append(e_idx)

        self.gate_nets = nn.ModuleDict()
        if self.use_gate:
            for j in self.senders:
                n_out = len(self.out_edges_by_sender[j])
                # Initialize bias=+0.5 so gates start ~62% open and explore before Lagrangian pressure tightens
                net = make_mlp(local_obs_dims[j], 32, n_out, num_layers=1, out_std=0.01)
                nn.init.constant_(net[-1].bias, 0.5)
                self.gate_nets[str(j)] = net

        # Per-agent actor MLPs (optional weight sharing across Index/Middle/Ring)
        self.shared_3f_names = {"Index", "Middle", "Ring"}
        self.shared_3f_id = {"Index": 0, "Middle": 1, "Ring": 2}
        self.actors = nn.ModuleList()
        self.shared_3f_actor: Optional[nn.Module] = None

        if self.share_3f:
            # Verify Index/Middle/Ring have identical local obs dim and act dim; pad neighbor count to max among them
            f3_idxs = [i for i, n in enumerate(agent_names) if n in self.shared_3f_names]
            assert len({local_obs_dims[i] for i in f3_idxs}) == 1
            assert len({act_dims[i] for i in f3_idxs}) == 1
            self.max_nb_3f = max(len(self.nb[i]) for i in f3_idxs)
            shared_in = local_obs_dims[f3_idxs[0]] + self.k_msg * self.max_nb_3f + 3  # +3 finger ID one-hot
            self.shared_3f_actor = make_mlp(shared_in, hidden, act_dims[f3_idxs[0]], num_layers=2, out_std=0.01)

        for i, name in enumerate(agent_names):
            if self.share_3f and name in self.shared_3f_names:
                self.actors.append(nn.Identity())
            else:
                in_d = local_obs_dims[i] + self.k_msg * len(self.nb[i])
                self.actors.append(make_mlp(in_d, hidden, act_dims[i], num_layers=2, out_std=0.01))

        self.log_std = nn.Parameter(-0.5 * torch.ones(self.total_act_dim))
        self.critic = make_mlp(global_dim, critic_hidden, critic_out_dim, num_layers=3, out_std=1.0)
        self.critic_out_dim = critic_out_dim

    def actor_params_per_agent(self) -> List[int]:
        res = []
        for i, name in enumerate(self.agent_names):
            if self.share_3f and name in self.shared_3f_names:
                p = count_params(self.shared_3f_actor)
            else:
                p = count_params(self.actors[i])
            if str(i) in self.encoders:
                p += count_params(self.encoders[str(i)])
            if str(i) in self.gate_nets:
                p += count_params(self.gate_nets[str(i)])
            p += self.act_dims[i]  # log_std slice
            res.append(p)
        return res

    def total_unique_actor_params(self) -> int:
        total = self.log_std.numel()
        if self.shared_3f_actor is not None:
            total += count_params(self.shared_3f_actor)
        for i, name in enumerate(self.agent_names):
            if not (self.share_3f and name in self.shared_3f_names):
                total += count_params(self.actors[i])
        total += count_params(self.encoders)
        total += count_params(self.gate_nets)
        return total

    def msg_capacity(self) -> int:
        return self.num_edges * self.k_msg

    def update_rms(self, global_s: torch.Tensor, local_obs: List[torch.Tensor]):
        self.global_rms.update(global_s)
        for i in range(self.N):
            self.local_rms[i].update(local_obs[i])

    def get_value(self, global_s: torch.Tensor) -> torch.Tensor:
        return self.critic(self.global_rms.normalize(global_s))

    def _compute_gates(
        self,
        norm_loc: List[torch.Tensor],
        gate_action: Optional[torch.Tensor],
        deterministic: bool,
    ):
        B = norm_loc[0].shape[0]
        device = norm_loc[0].device
        if not self.use_gate:
            comm_cost = torch.full((B,), float(self.num_edges * self.k_msg), device=device)
            return None, None, None, None, comm_cost

        logits = torch.zeros(B, self.num_edges, device=device)
        for j in self.senders:
            out_j = self.gate_nets[str(j)](norm_loc[j])  # (B, n_out_j)
            for local_k, e_idx in enumerate(self.out_edges_by_sender[j]):
                logits[:, e_idx] = out_j[:, local_k]

        probs = torch.sigmoid(logits)
        dist = torch.distributions.Bernoulli(probs=probs)
        if gate_action is None:
            if deterministic:
                gate_action = (probs > 0.5).float()
            else:
                gate_action = dist.sample()
        gate_logp = dist.log_prob(gate_action).sum(dim=-1)    # (B,)
        gate_ent = dist.entropy().sum(dim=-1)                 # (B,)
        comm_cost = gate_action.sum(dim=-1) * float(self.k_msg)
        return gate_action, gate_logp, gate_ent, probs, comm_cost

    def get_action_and_value(
        self,
        global_s: torch.Tensor,
        local_obs: List[torch.Tensor],
        action: Optional[torch.Tensor] = None,
        gate_action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = global_s.shape[0]
        device = global_s.device
        norm_loc = [self.local_rms[i].normalize(local_obs[i]) for i in range(self.N)]

        # 1. Encode messages & sample/apply gates
        msgs = {j: self.encoders[str(j)](norm_loc[j]) for j in self.senders}
        g_act, g_logp, g_ent, g_probs, comm_cost = self._compute_gates(norm_loc, gate_action, deterministic)

        # 2. Compute per-agent action means
        means_list: List[torch.Tensor] = []
        for i, name in enumerate(self.agent_names):
            parts = [norm_loc[i]]
            if self.k_msg > 0:
                for j in self.nb[i]:
                    m_ji = msgs[j]
                    if self.use_gate:
                        e_idx = self.edge_index_map[(j, i)]
                        m_ji = m_ji * g_act[:, e_idx:e_idx + 1]
                    parts.append(m_ji)
            if self.share_3f and name in self.shared_3f_names:
                pad_nb = self.max_nb_3f - len(self.nb[i])
                if pad_nb > 0 and self.k_msg > 0:
                    parts.append(torch.zeros(B, pad_nb * self.k_msg, device=device))
                oh = torch.zeros(B, 3, device=device)
                oh[:, self.shared_3f_id[name]] = 1.0
                parts.append(oh)
                means_list.append(self.shared_3f_actor(torch.cat(parts, dim=1)))
            else:
                means_list.append(self.actors[i](torch.cat(parts, dim=1)))

        # Assemble (B, total_act_dim) mean respecting actuator indices
        full_mean = torch.zeros(B, self.total_act_dim, device=device)
        for i, m_i in enumerate(means_list):
            full_mean[:, self.act_idx_t[i]] = m_i

        std = self.log_std.clamp(-3.0, 0.5).exp().expand_as(full_mean)
        dist = torch.distributions.Normal(full_mean, std)
        if action is None:
            action = full_mean if deterministic else dist.sample()

        lp_all = dist.log_prob(action)  # (B, 20)
        ent_all = dist.entropy()        # (B, 20)

        val = self.critic(self.global_rms.normalize(global_s))
        return {
            "action": action,
            "logp_per_act": lp_all,
            "entropy": ent_all.mean(dim=-1, keepdim=True),
            "value": val,
            "comm_cost": comm_cost,
            "gate_action": g_act,
            "gate_logp": g_logp,
            "gate_entropy": g_ent,
            "gate_probs": g_probs,
        }


def build_agent(method: str, slicer, device: torch.device, local_reward: bool = False):
    """Factory for all compared methods (supports both 20-DoF ShadowHand and 30-DoF LP Pick-and-Place)."""
    g_dim = slicer.global_dim
    act_dim = getattr(slicer, "total_act_dim", 20)
    c_out = slicer.N if local_reward else 1
    is_lp = (slicer.partition == "7agent_lp")
    cob_h = 48 if is_lp else 32
    cob_k = 2 if is_lp else 3

    if method == "central_big":
        return CentralActorCritic(g_dim, act_dim=act_dim, actor_hidden=256, actor_layers=3, critic_hidden=256).to(device)

    if method == "central_small":
        ref = HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=4, hidden=64,
        )
        target_p = ref.total_unique_actor_params()
        best_h = min(range(16, 256, 4), key=lambda h: abs(count_params(make_mlp(g_dim, h, act_dim, num_layers=2)) - target_p))
        return CentralActorCritic(g_dim, act_dim=act_dim, actor_hidden=best_h, actor_layers=2, critic_hidden=256).to(device)

    if method == "mappo_none":
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="none", partition=slicer.partition, k_msg=0, hidden=64, use_gate=False, critic_out_dim=c_out,
        ).to(device)

    if method in ("mappo_anat", "mappo_anat_5agent"):
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=4, hidden=64, use_gate=False, critic_out_dim=c_out,
        ).to(device)

    if method == "mappo_anat_share3f":
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=4, hidden=64, use_gate=False,
            share_3f=True, critic_out_dim=c_out,
        ).to(device)

    if method == "mappo_full":
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="full", partition=slicer.partition, k_msg=4, hidden=64, use_gate=False, critic_out_dim=c_out,
        ).to(device)

    if method.startswith("mappo_gated"):
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=4, hidden=64, use_gate=True, critic_out_dim=c_out,
        ).to(device)

    # --- Flagship LC & LP ('Cobblers vs Zhuge Liang') ---
    if method == "zhuge_liang":
        return CentralActorCritic(g_dim, act_dim=act_dim, actor_hidden=256, actor_layers=3, critic_hidden=256).to(device)

    if method == "zhuge_small":
        ref = HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=cob_k, hidden=cob_h,
        )
        target_p = ref.total_unique_actor_params()
        best_h = min(range(16, 200, 4), key=lambda h: abs(count_params(make_mlp(g_dim, h, act_dim, num_layers=2)) - target_p))
        return CentralActorCritic(g_dim, act_dim=act_dim, actor_hidden=best_h, actor_layers=2, critic_hidden=256).to(device)

    if method == "cobblers_blind":
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="none", partition=slicer.partition, k_msg=0, hidden=cob_h, use_gate=False, critic_out_dim=c_out,
        ).to(device)

    if method == "cobblers_anat":
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=cob_k, hidden=cob_h, use_gate=False, critic_out_dim=c_out,
        ).to(device)

    if method == "cobblers_gated":
        return HeteroNetworkActorCritic(
            g_dim, slicer.agent_names, slicer.local_obs_dims, slicer.act_dims, slicer.act_idx_t,
            topo="anatomical", partition=slicer.partition, k_msg=cob_k, hidden=cob_h, use_gate=True, critic_out_dim=c_out,
        ).to(device)

    raise ValueError(f"Unknown method: {method}")
