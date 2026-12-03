"""Task suite for Shadow Dexterous Hand:
- L1:   HandReachDense-v3 (low kinematic coupling)
- L1.5: HandThumbPinch-v0 (medium opposition coupling + asymmetric task cue to Thumb)
- L2:   HandManipulateBlockRotateZDense-v1 (high contact coupling)
"""
from __future__ import annotations

import warnings
import gymnasium as gym
import gymnasium_robotics as gr
import numpy as np

warnings.filterwarnings("ignore", message=".*AdroitHand.*")


def register_all():
    gym.register_envs(gr)


class HandThumbPinchEnv(gym.Wrapper):
    """L1.5 Custom Task: Thumb opposes a randomly selected target finger f* in {Index, Middle, Ring, Little}.

    At reset:
      - Randomly select target finger idx f_star in {0: Index, 1: Middle, 2: Ring, 3: Little}.
      - Use HandReach's physically reachable sampled goals for Thumb (tip 4) and f_star,
        and set p_meet = 0.5 * (dg_thumb + dg_fstar) as the pinch meeting point.
      - Record initial fingertip positions x_init for non-target fingers to keep them relaxed.

    Observation dict extends HandReach with:
      - 'pinch_target_onehot': (4,) float32
      - 'pinch_meet_pos': (3,) float32
      - 'init_tips': (15,) float32
    """

    def __init__(self, render_mode=None):
        register_all()
        base = gym.make("HandReachDense-v3", render_mode=render_mode)
        super().__init__(base)
        self.target_finger = 0
        self.p_meet = np.zeros(3, dtype=np.float32)
        self.init_tips = np.zeros(15, dtype=np.float32)
        self._rng = np.random.RandomState(0)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self.target_finger = int(self._rng.randint(0, 4))  # 0=FF, 1=MF, 2=RF, 3=LF
        ag = obs["achieved_goal"].reshape(5, 3)
        dg = obs["desired_goal"].reshape(5, 3)
        self.init_tips = ag.ravel().astype(np.float32).copy()
        # Physically reachable meeting point between thumb goal and target finger goal
        self.p_meet = (0.5 * (dg[4] + dg[self.target_finger])).astype(np.float32)
        return self._augment_obs(obs), info

    def _augment_obs(self, obs):
        oh = np.zeros(4, dtype=np.float32)
        oh[self.target_finger] = 1.0
        out = dict(obs)
        out["pinch_target_onehot"] = oh
        out["pinch_meet_pos"] = self.p_meet.copy()
        out["init_tips"] = self.init_tips.copy()
        return out

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        ag = obs["achieved_goal"].reshape(5, 3)
        x_th = ag[4]
        x_tg = ag[self.target_finger]
        d_pinch = float(np.linalg.norm(x_th - x_tg))
        midpoint = 0.5 * (x_th + x_tg)
        d_meet = float(np.linalg.norm(midpoint - self.p_meet))
        init_ag = self.init_tips.reshape(5, 3)
        other_err = 0.0
        for j in range(4):
            if j != self.target_finger:
                other_err += float(np.linalg.norm(ag[j] - init_ag[j]))
        # Dense reward scaled cleanly to O(0.1 - 1.0) per step
        reward = -(2.0 * d_pinch + 1.0 * d_meet + 0.2 * other_err)
        success = float((d_pinch < 0.020) and (d_meet < 0.030))
        info = dict(info)
        info["is_success"] = np.float32(success)
        info["d_pinch"] = d_pinch
        info["d_meet"] = d_meet
        info["target_finger"] = self.target_finger
        return self._augment_obs(obs), float(reward), term, trunc, info


class HandCobblersCageEnv(gym.Wrapper):
    """LC Flagship Task ('Three Cobblers Outwit Zhuge Liang'):
    Distributed-Sensing Multi-Finger Precision Caging on 20-DoF Shadow Hand.

    Physics & guaranteed reachability:
      - At reset, we sample a physically reachable 5-fingertip configuration `g` directly from
        HandReach's forward-kinematics goal generator, so every fingertip target g_i is 100% reachable.
      - Define the virtual caged object center p_obj = 0.5 * (g_thumb + mean(g_4fingers)),
        and each finger's local spherical offset u_i = g_i - p_obj.
      - 'Blind men & elephant' distributed sensing:
          * Wrist (2 DoF) senses ONLY depth p_obj[2] (z)
          * Thumb (5 DoF opposition hub) senses ONLY lateral p_obj[0] (x) + its local offset u_thumb
          * Four fingers (Index/Middle/Ring/Little) sense ONLY longitudinal p_obj[1] (y) + their own local offset u_i
        No single cobbler knows the full 3D object center p_obj = (x, y, z) without communication!
      - Force-closure centroid balance reward:
          r = -mean_i ||x_i - g_i||_2 - 1.5 * || 0.5*(x_thumb + mean(x_4fingers)) - p_obj ||_2
        Success: mean fingertip error < 15mm AND opposition centroid error < 10mm.
    """

    def __init__(self, render_mode=None):
        register_all()
        base = gym.make("HandReachDense-v3", render_mode=render_mode)
        super().__init__(base)
        self.g_targets = np.zeros((5, 3), dtype=np.float32)
        self.p_obj = np.zeros(3, dtype=np.float32)
        self.u_offsets = np.zeros((5, 3), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        dg = obs["desired_goal"].reshape(5, 3).astype(np.float32)
        self.g_targets = dg.copy()
        self.p_obj = (0.5 * (dg[4] + dg[:4].mean(axis=0))).astype(np.float32)
        self.u_offsets = (dg - self.p_obj[None, :]).astype(np.float32)
        return self._augment(obs), info

    def _augment(self, obs):
        out = dict(obs)
        out["p_obj"] = self.p_obj.copy()                 # (3,)
        out["u_offsets"] = self.u_offsets.ravel().copy() # (15,)
        out["g_targets"] = self.g_targets.ravel().copy() # (15,)
        return out

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        ag = obs["achieved_goal"].reshape(5, 3)
        tip_errs = np.linalg.norm(ag - self.g_targets, axis=1)  # (5,)
        mean_tip_err = float(tip_errs.mean())
        centroid = 0.5 * (ag[4] + ag[:4].mean(axis=0))
        centroid_err = float(np.linalg.norm(centroid - self.p_obj))
        reward = -(mean_tip_err + 1.5 * centroid_err)
        success = float((mean_tip_err < 0.015) and (centroid_err < 0.010))
        info = dict(info)
        info["is_success"] = np.float32(success)
        info["mean_tip_err_mm"] = mean_tip_err * 1000.0
        info["centroid_err_mm"] = centroid_err * 1000.0
        return self._augment(obs), float(reward), term, trunc, info


class FlatHandWrapper(gym.Wrapper):
    """Flattens dict observation into a fixed float32 1D vector for fast AsyncVectorEnv transport,
    and optionally supports actuator faults / morphology perturbation during evaluation/adaptation.

    Layout of flat vector:
      - L1 (HandReachDense-v3):
          [qpos(24), qvel(24), ag(15), dg(15)] -> 78 dims
      - L1.5 (HandThumbPinch-v0):
          [qpos(24), qvel(24), ag(15), pinch_onehot(4), p_meet(3), init_tips(15)] -> 85 dims
      - L2 (HandManipulateBlockRotateZDense-v1):
          [qpos(24), qvel(24), obj_qvel(6), ag(7), dg(7)] -> 68 dims
    """

    def __init__(self, task_name: str, render_mode=None, fault_cfg=None, morph_cfg=None):
        register_all()
        self.task_name = task_name
        if task_name == "L1":
            env = gym.make("HandReachDense-v3", render_mode=render_mode)
            self.flat_dim = 93
        elif task_name == "L1.5":
            env = HandThumbPinchEnv(render_mode=render_mode)
            self.flat_dim = 85
        elif task_name == "L2":
            env = gym.make("HandManipulateBlockRotateZDense-v1", render_mode=render_mode)
            self.flat_dim = 68
        elif task_name == "LC":
            env = HandCobblersCageEnv(render_mode=render_mode)
            # [qpos(24), qvel(24), ag(15), p_obj(3), u_offsets(15)] -> 81 dims
            self.flat_dim = 81
        else:
            raise ValueError(f"Unknown task_name: {task_name}")
        super().__init__(env)
        self.fault_cfg = fault_cfg  # dict(indices=[...], mode='lock'|'noise', scale=1.0)
        self.morph_cfg = morph_cfg  # dict(indices=[...], gain=0.6, bias=0.25)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.flat_dim,), dtype=np.float32)

    def _flatten(self, obs):
        o = obs["observation"].astype(np.float32)
        if self.task_name == "L1":
            # o is [qpos(24), qvel(24), ag(15)] (63); append dg(15) and explicit err=ag-dg(15) -> 93 dims
            ag = o[48:63]
            dg = obs["desired_goal"].astype(np.float32)
            return np.concatenate([o, dg, ag - dg], axis=0)
        elif self.task_name == "L1.5":
            return np.concatenate(
                [o, obs["pinch_target_onehot"], obs["pinch_meet_pos"], obs["init_tips"]], axis=0
            ).astype(np.float32)
        elif self.task_name == "L2":
            # o is [qpos(24), qvel(24), obj_qvel(6), ag(7)] (61)
            dg = obs["desired_goal"].astype(np.float32)
            return np.concatenate([o, dg], axis=0)
        elif self.task_name == "LC":
            # o is [qpos(24), qvel(24), ag(15)] (63); append p_obj(3) and u_offsets(15) -> 81 dims
            # Note: Central Zhuge Liang gets ALL 81 dims (full p_obj=(x,y,z) + all u_offsets),
            # whereas each Cobbler only gets its partial coordinate of p_obj!
            return np.concatenate([o, obs["p_obj"], obs["u_offsets"]], axis=0).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._flatten(obs), info

    def step(self, action):
        act = np.asarray(action, dtype=np.float32).copy()
        if self.morph_cfg is not None:
            ix = self.morph_cfg["indices"]
            act[ix] = np.clip(act[ix] * self.morph_cfg.get("gain", 1.0) + self.morph_cfg.get("bias", 0.0), -1.0, 1.0)
        if self.fault_cfg is not None:
            ix = self.fault_cfg["indices"]
            mode = self.fault_cfg.get("mode", "lock")
            if mode == "lock":
                act[ix] = 0.0
            elif mode == "noise":
                act[ix] = np.clip(act[ix] + np.random.randn(len(ix)) * self.fault_cfg.get("scale", 0.5), -1.0, 1.0)
        obs, r, term, trunc, info = self.env.step(act)
        return self._flatten(obs), float(r), term, trunc, info


def make_flat_env_fn(task_name: str, seed: int = 0, fault_cfg=None, morph_cfg=None):
    def _thunk():
        env = FlatHandWrapper(task_name, fault_cfg=fault_cfg, morph_cfg=morph_cfg)
        env.action_space.seed(seed)
        return env
    return _thunk


def make_vec_env(task_name: str, num_envs: int, seed: int = 0, async_vec: bool = True, fault_cfg=None, morph_cfg=None):
    fns = [make_flat_env_fn(task_name, seed + i, fault_cfg=fault_cfg, morph_cfg=morph_cfg) for i in range(num_envs)]
    if async_vec and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)
