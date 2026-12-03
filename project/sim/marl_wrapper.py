"""Multi-agent slicing for Shadow Hand:
1. BatchFingerSlicer: GPU-friendly tensor slicer for high-throughput AsyncVectorEnv training.
2. ShadowHandParallelEnv: PettingZoo ParallelEnv compliant wrapper for API verification.
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import torch
import gymnasium as gym
from pettingzoo import ParallelEnv

from sim.finger_partition import (
    get_partition_dicts,
    indices_from_names,
    joint_indices_from_names,
)
from sim.tasks import FlatHandWrapper


class BatchFingerSlicer:
    """Slices flattened Shadow Hand observations (B, flat_dim) into:
      - global_state (B, global_dim)
      - per-agent local observations: list of (B, obs_dim_i)
      - per-agent actions <-> assembled (B, 20) action tensor
      - optional per-finger local rewards for L1
    """

    def __init__(self, task_name: str, partition: str = "6agent", device: torch.device = torch.device("cpu")):
        self.task_name = task_name
        self.partition = partition
        self.device = device

        # Dynamically verify actuator & joint names from a single env instance
        probe = FlatHandWrapper(task_name)
        base_model = probe.unwrapped.model
        act_names = [base_model.actuator(i).name for i in range(base_model.nu)]
        jnt_names = list(probe.unwrapped._model_names.joint_names)
        self.flat_dim = probe.flat_dim
        probe.close()

        act_part, jnt_part, tip_part = get_partition_dicts(partition)
        self.agent_names: List[str] = list(act_part.keys())
        self.N = len(self.agent_names)

        self.act_idx_dict = indices_from_names(act_names, act_part)
        self.jnt_idx_dict = joint_indices_from_names(jnt_names, jnt_part)
        self.tip_idx_dict = tip_part

        self.act_idx_list = [self.act_idx_dict[a] for a in self.agent_names]
        self.jnt_idx_list = [self.jnt_idx_dict[a] for a in self.agent_names]
        self.act_dims = [len(ix) for ix in self.act_idx_list]
        assert sum(self.act_dims) == 20
        assert sum(len(ix) for ix in self.jnt_idx_list) == 24

        # Precompute torch index tensors for fast GPU slicing
        self.act_idx_t = [torch.tensor(ix, dtype=torch.long, device=device) for ix in self.act_idx_list]
        self.jnt_idx_t = [torch.tensor(ix, dtype=torch.long, device=device) for ix in self.jnt_idx_list]

        # Compute local obs dims by dry-running a dummy batch
        dummy = torch.zeros(1, self.flat_dim, device=device)
        loc = self.slice_obs(dummy)
        self.local_obs_dims = [x.shape[1] for x in loc]
        self.global_dim = self.flat_dim

    def to(self, device: torch.device):
        self.device = device
        self.act_idx_t = [t.to(device) for t in self.act_idx_t]
        self.jnt_idx_t = [t.to(device) for t in self.jnt_idx_t]
        return self

    def slice_obs(self, flat_obs: torch.Tensor) -> List[torch.Tensor]:
        """flat_obs: (B, flat_dim) -> list of N tensors (B, d_obs_i)."""
        qpos = flat_obs[:, 0:24]
        qvel = flat_obs[:, 24:48]
        outs: List[torch.Tensor] = []

        if self.task_name == "L1":
            # flat: [qpos(24), qvel(24), ag(15), dg(15)]
            ag = flat_obs[:, 48:63].view(-1, 5, 3)
            dg = flat_obs[:, 63:78].view(-1, 5, 3)
            err = ag - dg  # (B, 5, 3)
            mean_err = err.mean(dim=1)  # (B, 3)
            for i, name in enumerate(self.agent_names):
                jix = self.jnt_idx_t[i]
                parts = [qpos[:, jix], qvel[:, jix]]
                tips = self.tip_idx_dict[name]
                if len(tips) > 0:
                    t0 = tips[0]
                    parts += [ag[:, t0, :], dg[:, t0, :], err[:, t0, :]]
                if "Wrist" in name:
                    parts.append(mean_err)
                outs.append(torch.cat(parts, dim=1))

        elif self.task_name == "L1.5":
            # flat: [qpos(24), qvel(24), ag(15), pinch_onehot(4), p_meet(3), init_tips(15)]
            ag = flat_obs[:, 48:63].view(-1, 5, 3)
            oh = flat_obs[:, 63:67]        # (B, 4) - ONLY visible to Thumb!
            p_meet = flat_obs[:, 67:70]    # (B, 3) - ONLY visible to Thumb!
            init_tips = flat_obs[:, 70:85].view(-1, 5, 3)
            for i, name in enumerate(self.agent_names):
                jix = self.jnt_idx_t[i]
                parts = [qpos[:, jix], qvel[:, jix]]
                tips = self.tip_idx_dict[name]
                if len(tips) > 0:
                    t0 = tips[0]
                    parts += [ag[:, t0, :], ag[:, t0, :] - init_tips[:, t0, :]]
                if name == "Thumb":
                    # Task intent (which finger to oppose & meeting point) is delivered ONLY to Thumb
                    parts += [oh, p_meet, ag[:, 4, :] - p_meet]
                outs.append(torch.cat(parts, dim=1))

        elif self.task_name == "L2":
            # flat: [qpos(24), qvel(24), obj_qvel(6), ag(7), dg(7)]
            obj_common = flat_obs[:, 48:68]  # 20-dim shared visual object state
            for i, name in enumerate(self.agent_names):
                jix = self.jnt_idx_t[i]
                outs.append(torch.cat([qpos[:, jix], qvel[:, jix], obj_common], dim=1))

        elif self.task_name == "LC":
            # flat: [qpos(24), qvel(24), ag(15), p_obj(3), u_offsets(15)] -> 81 dims
            # Distributed partial sensing ('blind men & elephant'):
            #   Wrist: ONLY p_obj_z (depth)
            #   Thumb: ONLY p_obj_x (lateral) + own tip + own offset u_thumb
            #   Index/Middle/Ring/Little: ONLY p_obj_y (longitudinal) + own tip + own offset u_i
            ag = flat_obs[:, 48:63].view(-1, 5, 3)
            p_obj = flat_obs[:, 63:66]  # (B, 3)
            u_off = flat_obs[:, 66:81].view(-1, 5, 3)
            for i, name in enumerate(self.agent_names):
                jix = self.jnt_idx_t[i]
                parts = [qpos[:, jix], qvel[:, jix]]
                if name == "Wrist":
                    parts.append(p_obj[:, 2:3])  # depth z only
                elif name == "Thumb":
                    parts += [ag[:, 4, :], u_off[:, 4, :], p_obj[:, 0:1]]  # lateral x only
                else:
                    t0 = self.tip_idx_dict[name][0]
                    parts += [ag[:, t0, :], u_off[:, t0, :], p_obj[:, 1:2]]  # longitudinal y only
                outs.append(torch.cat(parts, dim=1))
        else:
            raise ValueError(self.task_name)
        return outs

    def assemble_actions(self, per_agent_actions: List[torch.Tensor]) -> torch.Tensor:
        """Assemble list of (B, d_a_i) into (B, 20) respecting actuator index mapping."""
        B = per_agent_actions[0].shape[0]
        out = torch.zeros(B, 20, dtype=per_agent_actions[0].dtype, device=per_agent_actions[0].device)
        for i, a_i in enumerate(per_agent_actions):
            out[:, self.act_idx_t[i]] = a_i
        return out

    def split_actions(self, flat_action: torch.Tensor) -> List[torch.Tensor]:
        """Split (B, 20) into list of (B, d_a_i)."""
        return [flat_action[:, self.act_idx_t[i]] for i in range(self.N)]

    def local_rewards_l1(self, next_flat_obs: torch.Tensor, global_reward: torch.Tensor) -> torch.Tensor:
        """For L1 (HandReachDense): compute per-agent local distance reward (B, N).
        Each finger gets -||ag_i - dg_i||_2; Wrist gets global_reward (mean palm alignment).
        """
        ag = next_flat_obs[:, 48:63].view(-1, 5, 3)
        dg = next_flat_obs[:, 63:78].view(-1, 5, 3)
        dists = torch.linalg.norm(ag - dg, dim=-1)  # (B, 5)
        rews = []
        for name in self.agent_names:
            tips = self.tip_idx_dict[name]
            if len(tips) > 0:
                rews.append(-dists[:, tips[0]])
            else:
                rews.append(global_reward)
        return torch.stack(rews, dim=1)

    def local_rewards_lc(self, next_flat_obs: torch.Tensor, global_reward: torch.Tensor) -> torch.Tensor:
        """For LC (HandCobblersCage): each finger gets its local contact error -||x_i - g_i||
        plus shared opposition centroid balance -1.5*||centroid - p_obj||; Wrist gets global_reward."""
        ag = next_flat_obs[:, 48:63].view(-1, 5, 3)
        p_obj = next_flat_obs[:, 63:66]
        u_off = next_flat_obs[:, 66:81].view(-1, 5, 3)
        g = p_obj.unsqueeze(1) + u_off  # (B, 5, 3)
        dists = torch.linalg.norm(ag - g, dim=-1)  # (B, 5)
        centroid = 0.5 * (ag[:, 4, :] + ag[:, :4, :].mean(dim=1))
        c_err = torch.linalg.norm(centroid - p_obj, dim=-1)  # (B,)
        rews = []
        for name in self.agent_names:
            tips = self.tip_idx_dict[name]
            if len(tips) > 0:
                rews.append(-(dists[:, tips[0]] + 1.5 * c_err))
            else:
                rews.append(global_reward)
        return torch.stack(rews, dim=1)


class ShadowHandParallelEnv(ParallelEnv):
    """Standard PettingZoo ParallelEnv wrapper over FlatHandWrapper."""

    metadata = {"render_modes": ["rgb_array"], "name": "shadow_hand_marl_v0"}

    def __init__(self, task_name: str = "L1", partition: str = "6agent", render_mode=None):
        super().__init__()
        self.task_name = task_name
        self.partition = partition
        self.render_mode = render_mode
        self._env = FlatHandWrapper(task_name, render_mode=render_mode)
        self.slicer = BatchFingerSlicer(task_name, partition=partition, device=torch.device("cpu"))
        self.possible_agents = list(self.slicer.agent_names)
        self.agents = list(self.possible_agents)
        self._obs_spaces = {
            a: gym.spaces.Box(-np.inf, np.inf, shape=(self.slicer.local_obs_dims[i],), dtype=np.float32)
            for i, a in enumerate(self.possible_agents)
        }
        self._act_spaces = {
            a: gym.spaces.Box(-1.0, 1.0, shape=(self.slicer.act_dims[i],), dtype=np.float32)
            for i, a in enumerate(self.possible_agents)
        }

    def observation_space(self, agent):
        return self._obs_spaces[agent]

    def action_space(self, agent):
        return self._act_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        flat_obs, info = self._env.reset(seed=seed, options=options)
        loc = self.slicer.slice_obs(torch.from_numpy(flat_obs).unsqueeze(0))
        obs_dict = {a: loc[i].squeeze(0).numpy() for i, a in enumerate(self.agents)}
        infos = {a: dict(info) for a in self.agents}
        return obs_dict, infos

    def step(self, actions: Dict[str, np.ndarray]):
        act_list = [torch.as_tensor(actions[a], dtype=torch.float32).unsqueeze(0) for a in self.possible_agents]
        full_act = self.slicer.assemble_actions(act_list).squeeze(0).numpy()
        flat_obs, r, term, trunc, info = self._env.step(full_act)
        loc = self.slicer.slice_obs(torch.from_numpy(flat_obs).unsqueeze(0))
        obs_dict = {a: loc[i].squeeze(0).numpy() for i, a in enumerate(self.possible_agents)}
        rewards = {a: float(r) for a in self.possible_agents}
        terms = {a: bool(term) for a in self.possible_agents}
        truncs = {a: bool(trunc) for a in self.possible_agents}
        infos = {a: dict(info) for a in self.possible_agents}
        if term or trunc:
            self.agents = []
        return obs_dict, rewards, terms, truncs, infos

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()


if __name__ == "__main__":
    from pettingzoo.test import parallel_api_test

    for t in ("L1", "L1.5", "L2"):
        env = ShadowHandParallelEnv(task_name=t, partition="6agent")
        parallel_api_test(env, num_cycles=20)
        print(f"PettingZoo parallel_api_test PASSED for {t} (6agent): obs_dims={env.slicer.local_obs_dims}, act_dims={env.slicer.act_dims}")
        env.close()
    env5 = ShadowHandParallelEnv(task_name="L1", partition="5agent")
    parallel_api_test(env5, num_cycles=20)
    print(f"PettingZoo parallel_api_test PASSED for L1 (5agent): obs_dims={env5.slicer.local_obs_dims}, act_dims={env5.slicer.act_dims}")
    env5.close()
