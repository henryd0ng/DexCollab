"""CleanRL-style PPO / MAPPO + Lagrangian CMDP gated communication trainer for Shadow Hand.
Uses per-actuator PPO trust-region clipping across ALL methods (centralized & decentralized)
so that 20D centralized policies and 2-5D per-finger policies share identical per-DoF update scales.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

from sim.tasks import make_vec_env
from sim.marl_wrapper import BatchFingerSlicer
from algos.networks import build_agent


def _quat_angle_err(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Angle in radians between quaternions q1, q2 of shape (..., 4)."""
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def evaluate_policy(
    model,
    slicer: BatchFingerSlicer,
    task_name: str,
    n_episodes: int = 24,
    seed: int = 999,
    fault_cfg=None,
    morph_cfg=None,
    device: torch.device = torch.device("cpu"),
    envs=None,
) -> Dict:
    """Deterministic evaluation over n_episodes. Returns mean return, success rate, physical aux error, comm & gate rates."""
    model.eval()
    own_envs = envs is None
    if own_envs:
        n_envs = min(8, n_episodes)
        envs = make_vec_env(task_name, n_envs, seed=seed, async_vec=False, fault_cfg=fault_cfg, morph_cfg=morph_cfg)
    else:
        n_envs = envs.num_envs
    obs_np, _ = envs.reset(seed=seed)

    ep_returns: List[float] = []
    ep_success: List[float] = []
    ep_comm: List[float] = []
    ep_aux: List[float] = []        # L1: mean_finger_err_mm, L1.5: pinch_err_mm, L2: rot_err_rad
    ep_succ_relax: List[float] = [] # L1: all 5 fingers < 20mm
    ep_per_tip_mm: List[np.ndarray] = []  # L1: (5,) terminal distance per finger in mm
    gate_prob_sum = None
    gate_steps = 0

    cur_ret = np.zeros(n_envs, dtype=np.float64)
    cur_succ = np.zeros(n_envs, dtype=np.float64)
    cur_comm = np.zeros(n_envs, dtype=np.float64)
    cur_len = np.zeros(n_envs, dtype=np.int32)
    last_obs = obs_np.copy()

    with torch.no_grad():
        while len(ep_returns) < n_episodes:
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            loc_obs = slicer.slice_obs(obs_t)
            out = model.get_action_and_value(obs_t, loc_obs, deterministic=True)
            act_np = out["action"].clamp(-1.0, 1.0).cpu().numpy()
            comm_np = out["comm_cost"].cpu().numpy()
            if out["gate_probs"] is not None:
                gp = (out["gate_probs"] > 0.5).float().mean(dim=0).cpu().numpy()
                gate_prob_sum = gp if gate_prob_sum is None else (gate_prob_sum + gp)
                gate_steps += 1

            last_obs = obs_np
            obs_np, rew, term, trunc, infos = envs.step(act_np)
            done = np.logical_or(term, trunc)
            cur_ret += rew
            cur_comm += comm_np
            cur_len += 1

            if "is_success" in infos:
                succ_arr = np.asarray(infos["is_success"], dtype=np.float64)
                cur_succ = np.maximum(cur_succ, succ_arr)

            for i in range(n_envs):
                if done[i] and len(ep_returns) < n_episodes:
                    ep_returns.append(float(cur_ret[i]))
                    ep_success.append(float(cur_succ[i]))
                    ep_comm.append(float(cur_comm[i] / max(1, cur_len[i])))

                    # Compute terminal physical error from last_obs (pre-autoreset)
                    lo = last_obs[i]
                    if task_name == "L1":
                        ag = lo[48:63].reshape(5, 3)
                        dg = lo[63:78].reshape(5, 3)
                        d_mm = np.linalg.norm(ag - dg, axis=1) * 1000.0  # (5,) in mm
                        ep_aux.append(float(d_mm.mean()))
                        ep_succ_relax.append(float((d_mm < 20.0).all()))
                        ep_per_tip_mm.append(d_mm)
                    elif task_name == "L1.5":
                        ag = lo[48:63].reshape(5, 3)
                        tf = int(np.argmax(lo[63:67]))
                        d_pinch_mm = float(np.linalg.norm(ag[4] - ag[tf]) * 1000.0)
                        ep_aux.append(d_pinch_mm)
                        ep_succ_relax.append(float(cur_succ[i]))
                    elif task_name == "L2":
                        ag_q = lo[54:61][3:7]
                        dg_q = lo[61:68][3:7]
                        ep_aux.append(float(_quat_angle_err(ag_q, dg_q)))
                        ep_succ_relax.append(float(cur_succ[i]))
                    elif task_name == "LC":
                        ag = lo[48:63].reshape(5, 3)
                        p_obj = lo[63:66]
                        u_off = lo[66:81].reshape(5, 3)
                        g = p_obj[None, :] + u_off
                        d_mm = np.linalg.norm(ag - g, axis=1) * 1000.0
                        ep_aux.append(float(d_mm.mean()))
                        ep_succ_relax.append(float(cur_succ[i]))
                        ep_per_tip_mm.append(d_mm)

                    cur_ret[i] = 0.0
                    cur_succ[i] = 0.0
                    cur_comm[i] = 0.0
                    cur_len[i] = 0

    if own_envs:
        envs.close()
    model.train()
    res = {
        "eval_return": float(np.mean(ep_returns)),
        "eval_return_std": float(np.std(ep_returns)),
        "eval_success": float(np.mean(ep_success)),
        "eval_succ_relax": float(np.mean(ep_succ_relax)),
        "eval_aux": float(np.mean(ep_aux)),
        "eval_comm": float(np.mean(ep_comm)),
    }
    if ep_per_tip_mm:
        res["per_tip_mm"] = np.mean(ep_per_tip_mm, axis=0).tolist()
    if gate_prob_sum is not None and gate_steps > 0:
        res["gate_rates"] = (gate_prob_sum / gate_steps).tolist()
    return res


def train_ppo(
    task_name: str,
    method: str,
    seed: int = 0,
    total_timesteps: int = 350_000,
    num_envs: int = 8,
    num_steps: int = 128,
    lr: float = 1e-3,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    update_epochs: int = 5,
    num_minibatches: int = 4,
    clip_coef: float = 0.2,
    ent_coef: float = 0.001,
    gate_ent_coef: float = 0.005,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    reward_scale: float = 10.0,
    partition: str = "6agent",
    local_reward: bool = False,
    comm_budget_frac: Optional[float] = None,
    lambda_lr: float = 0.06,
    cmdp_warmup_steps: int = 50_000,
    eval_every: int = 50_000,
    ckpt_path: Optional[str] = None,
    resume_ckpt: Optional[str] = None,
    freeze_except: Optional[str] = None,
    morph_cfg=None,
    async_vec: bool = False,
    device_str: str = "cpu",
    label: Optional[str] = None,
) -> Dict:
    """Unified PPO/MAPPO (+ CMDP Lagrangian gated comm) training loop."""
    if device_str == "cpu":
        torch.set_num_threads(1)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    method_label = label or method
    slicer = BatchFingerSlicer(task_name, partition=partition, device=device)
    use_local_r = bool(local_reward and task_name in ("L1", "LC"))
    model = build_agent(method, slicer, device=device, local_reward=use_local_r)

    if resume_ckpt is not None and os.path.exists(resume_ckpt):
        sd = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(sd["model"])

    if freeze_except is not None and not model.is_central:
        target_i = slicer.agent_names.index(freeze_except)
        for p in model.parameters():
            p.requires_grad = False
        for p in model.actors[target_i].parameters():
            p.requires_grad = True
        if str(target_i) in model.encoders:
            for p in model.encoders[str(target_i)].parameters():
                p.requires_grad = True
        if str(target_i) in model.gate_nets:
            for p in model.gate_nets[str(target_i)].parameters():
                p.requires_grad = True
        for p in model.critic.parameters():
            p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, eps=1e-5)

    use_cmdp = bool(model.use_gate and comm_budget_frac is not None)
    max_comm = float(model.msg_capacity())
    target_comm = float(comm_budget_frac * max_comm) if use_cmdp else max_comm
    lam_comm = 0.0

    envs = make_vec_env(task_name, num_envs, seed=seed * 100, async_vec=async_vec, morph_cfg=morph_cfg)
    eval_envs = make_vec_env(task_name, 8, seed=777, async_vec=False, morph_cfg=morph_cfg)
    obs_np, _ = envs.reset(seed=seed * 100)
    next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, device=device)

    batch_size = num_envs * num_steps
    minibatch_size = batch_size // num_minibatches
    num_updates = max(1, total_timesteps // batch_size)
    c_out = 1 if model.is_central else model.critic_out_dim

    # Precompute map from each of 20 actuators -> its critic head index (for local_reward)
    act_to_agent = torch.zeros(20, dtype=torch.long, device=device)
    if c_out > 1:
        for i, ix in enumerate(slicer.act_idx_t):
            act_to_agent[ix] = i

    b_obs = torch.zeros((num_steps, num_envs, slicer.global_dim), device=device)
    b_act = torch.zeros((num_steps, num_envs, 20), device=device)
    b_logp = torch.zeros((num_steps, num_envs, 20), device=device)
    b_rew = torch.zeros((num_steps, num_envs, c_out), device=device)
    b_done = torch.zeros((num_steps, num_envs), device=device)
    b_val = torch.zeros((num_steps, num_envs, c_out), device=device)
    b_comm = torch.zeros((num_steps, num_envs), device=device)
    if model.use_gate:
        b_gact = torch.zeros((num_steps, num_envs, model.num_edges), device=device)
        b_glogp = torch.zeros((num_steps, num_envs), device=device)
    else:
        b_gact = None
        b_glogp = None

    logs: List[Dict] = []
    global_step = 0
    best_eval_ret = -1e9
    t0 = time.time()

    ev0 = evaluate_policy(model, slicer, task_name, n_episodes=24, seed=777, morph_cfg=morph_cfg, device=device, envs=eval_envs)
    logs.append({
        "task": task_name, "method": method_label, "partition": partition, "seed": seed,
        "step": 0, "eval_return": ev0["eval_return"], "eval_success": ev0["eval_success"],
        "eval_succ_relax": ev0["eval_succ_relax"], "eval_aux": ev0["eval_aux"],
        "eval_comm": ev0["eval_comm"], "lam_comm": lam_comm, "sps": 0.0,
    })
    next_eval = eval_every
    ev = ev0

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = lr * max(0.1, frac)

        for step in range(num_steps):
            global_step += num_envs
            b_obs[step] = next_obs
            b_done[step] = next_done

            loc_obs = slicer.slice_obs(next_obs)
            if freeze_except is None:
                if model.is_central:
                    model.obs_rms.update(next_obs)
                else:
                    model.update_rms(next_obs, loc_obs)

            with torch.no_grad():
                out = model.get_action_and_value(next_obs, loc_obs, deterministic=False)
                b_act[step] = out["action"]
                b_logp[step] = out["logp_per_act"]
                b_val[step] = out["value"]
                b_comm[step] = out["comm_cost"]
                if model.use_gate:
                    b_gact[step] = out["gate_action"]
                    b_glogp[step] = out["gate_logp"]

            act_env = out["action"].clamp(-1.0, 1.0).cpu().numpy()
            obs_np, rew_np, term_np, trunc_np, _ = envs.step(act_env)
            done_np = np.logical_or(term_np, trunc_np)

            next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)
            rew_t = torch.as_tensor(rew_np, dtype=torch.float32, device=device)

            if c_out == 1:
                step_r = rew_t.unsqueeze(1) * reward_scale
            elif task_name == "LC":
                step_r = slicer.local_rewards_lc(next_obs, rew_t) * reward_scale
            else:
                step_r = slicer.local_rewards_l1(next_obs, rew_t) * reward_scale

            if use_cmdp and max_comm > 0:
                norm_c = (b_comm[step] / max_comm).unsqueeze(1)
                step_r = step_r - lam_comm * norm_c

            b_rew[step] = step_r

        if use_cmdp and max_comm > 0 and global_step >= cmdp_warmup_steps:
            mean_c_norm = float(b_comm.mean().item()) / max_comm
            target_c_norm = target_comm / max_comm
            lam_comm = float(np.clip(lam_comm + lambda_lr * (mean_c_norm - target_c_norm), 0.0, 3.0))

        with torch.no_grad():
            next_val = model.get_value(next_obs)
            b_adv = torch.zeros_like(b_rew)
            last_gae = torch.zeros((num_envs, c_out), device=device)
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_nonterm = (1.0 - next_done).unsqueeze(1)
                    next_v = next_val
                else:
                    next_nonterm = (1.0 - b_done[t + 1]).unsqueeze(1)
                    next_v = b_val[t + 1]
                delta = b_rew[t] + gamma * next_v * next_nonterm - b_val[t]
                last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
                b_adv[t] = last_gae
            b_returns = b_adv + b_val

        f_obs = b_obs.reshape(-1, slicer.global_dim)
        f_act = b_act.reshape(-1, 20)
        f_logp = b_logp.reshape(-1, 20)
        f_adv = b_adv.reshape(-1, c_out)
        f_ret = b_returns.reshape(-1, c_out)
        f_gact = b_gact.reshape(-1, model.num_edges) if model.use_gate else None
        f_glogp = b_glogp.reshape(-1) if model.use_gate else None

        inds = np.arange(batch_size)
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start:start + minibatch_size]
                mb_obs = f_obs[mb]
                mb_loc = slicer.slice_obs(mb_obs)
                out = model.get_action_and_value(
                    mb_obs, mb_loc, action=f_act[mb],
                    gate_action=(f_gact[mb] if model.use_gate else None),
                    deterministic=False,
                )

                # Per-actuator aligned PPO clipped surrogate (identical trust-region scale across all methods)
                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean(dim=0, keepdim=True)) / (mb_adv.std(dim=0, keepdim=True) + 1e-8)
                if c_out == 1:
                    adv_20 = mb_adv.expand(-1, 20)
                else:
                    adv_20 = mb_adv[:, act_to_agent]  # (mb, 20)

                log_ratio = torch.clamp(out["logp_per_act"] - f_logp[mb], -5.0, 5.0)
                ratio = log_ratio.exp()
                pg1 = -adv_20 * ratio
                pg2 = -adv_20 * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                gate_loss = torch.tensor(0.0, device=device)
                gate_ent_bonus = torch.tensor(0.0, device=device)
                if model.use_gate:
                    team_adv = f_adv[mb].mean(dim=1)
                    team_adv = (team_adv - team_adv.mean()) / (team_adv.std() + 1e-8)
                    g_ratio = torch.clamp(out["gate_logp"] - f_glogp[mb], -5.0, 5.0).exp()
                    gpg1 = -team_adv * g_ratio
                    gpg2 = -team_adv * torch.clamp(g_ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    gate_loss = torch.max(gpg1, gpg2).mean()
                    # Direct differentiable Lagrangian cost term on gate probabilities for smooth budget tracking
                    if use_cmdp and max_comm > 0 and lam_comm > 0 and out["gate_probs"] is not None:
                        gate_loss = gate_loss + 0.08 * lam_comm * out["gate_probs"].mean()
                    gate_ent_bonus = out["gate_entropy"].mean()

                v_loss = 0.5 * ((out["value"] - f_ret[mb]) ** 2).mean()
                ent_bonus = out["entropy"].mean()
                loss = pg_loss + gate_loss + vf_coef * v_loss - ent_coef * ent_bonus - gate_ent_coef * gate_ent_bonus

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()

        if global_step >= next_eval or update == num_updates:
            sps = global_step / max(1e-3, time.time() - t0)
            ev = evaluate_policy(model, slicer, task_name, n_episodes=24, seed=777, morph_cfg=morph_cfg, device=device, envs=eval_envs)
            row = {
                "task": task_name, "method": method_label, "partition": partition, "seed": seed,
                "step": global_step, "eval_return": ev["eval_return"], "eval_success": ev["eval_success"],
                "eval_succ_relax": ev["eval_succ_relax"], "eval_aux": ev["eval_aux"],
                "eval_comm": ev["eval_comm"], "lam_comm": lam_comm, "sps": round(sps, 1),
            }
            logs.append(row)
            if ckpt_path is not None and (ev["eval_return"] >= best_eval_ret or update == num_updates):
                if ev["eval_return"] >= best_eval_ret:
                    best_eval_ret = ev["eval_return"]
                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                torch.save({
                    "model": model.state_dict(),
                    "task": task_name, "method": method, "label": method_label,
                    "partition": partition, "seed": seed, "local_reward": use_local_r,
                    "step": global_step, "eval": ev, "edges": getattr(model, "edges", []),
                    "agent_names": slicer.agent_names,
                }, ckpt_path)
            print(
                f"[{task_name}|{method_label}|s{seed}] step={global_step:7d} ret={ev['eval_return']:7.2f} "
                f"succ={ev['eval_success']:.3f} aux={ev['eval_aux']:5.1f} comm={ev['eval_comm']:5.1f} "
                f"lam={lam_comm:.3f} sps={sps:.0f}",
                flush=True,
            )
            next_eval += eval_every

    envs.close()
    eval_envs.close()
    return {"logs": logs, "final_eval": logs[-1], "gate_rates": ev.get("gate_rates", None)}
