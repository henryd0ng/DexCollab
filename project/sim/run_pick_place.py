"""Training & calibration runner for 30-DoF Adroit Pick-and-Place (Task LP: Cobblers vs Zhuge Liang).
Usage:
  python sim/run_pick_place.py --mode calibrate --workers 3
  python sim/run_pick_place.py --mode full --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.pick_place_env import PickPlaceSlicer, make_lp_vec_env
from algos.networks import build_agent

RES_DIR = os.path.join(ROOT, "results", "pick_place")
CKPT_DIR = os.path.join(RES_DIR, "ckpts")
os.makedirs(CKPT_DIR, exist_ok=True)


def evaluate_lp(model, slicer: PickPlaceSlicer, n_episodes: int = 24, seed: int = 999, envs=None) -> Dict:
    model.eval()
    own = envs is None
    if own:
        n_envs = min(8, n_episodes)
        envs = make_lp_vec_env(n_envs, seed=seed, eval_mode=True)
    else:
        n_envs = envs.num_envs
    obs_np, _ = envs.reset(seed=seed)

    ep_ret, ep_succ, ep_lift, ep_err, ep_comm = [], [], [], [], []
    cur_ret = np.zeros(n_envs, dtype=np.float64)
    cur_succ = np.zeros(n_envs, dtype=np.float64)
    cur_lift = np.zeros(n_envs, dtype=np.float64)
    cur_comm = np.zeros(n_envs, dtype=np.float64)
    cur_len = np.zeros(n_envs, dtype=np.int32)
    last_err = np.zeros(n_envs, dtype=np.float64)
    gate_sum, gate_steps = None, 0

    with torch.no_grad():
        while len(ep_ret) < n_episodes:
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32)
            loc = slicer.slice_obs(obs_t)
            out = model.get_action_and_value(obs_t, loc, deterministic=True)
            act_np = out["action"].clamp(-1.0, 1.0).numpy()
            comm_np = out["comm_cost"].numpy()
            if out["gate_probs"] is not None:
                gp = (out["gate_probs"] > 0.5).float().mean(dim=0).numpy()
                gate_sum = gp if gate_sum is None else (gate_sum + gp)
                gate_steps += 1

            obs_np, rew, term, trunc, infos = envs.step(act_np)
            done = np.logical_or(term, trunc)
            cur_ret += rew
            cur_comm += comm_np
            cur_len += 1
            if "is_success" in infos:
                cur_succ = np.maximum(cur_succ, np.asarray(infos["is_success"], dtype=np.float64))
            if "grasp_lift" in infos:
                cur_lift = np.maximum(cur_lift, np.asarray(infos["grasp_lift"], dtype=np.float64))
            if "place_err_cm" in infos:
                last_err = np.asarray(infos["place_err_cm"], dtype=np.float64)

            for i in range(n_envs):
                if done[i] and len(ep_ret) < n_episodes:
                    ep_ret.append(float(cur_ret[i]))
                    ep_succ.append(float(cur_succ[i]))
                    ep_lift.append(float(cur_lift[i]))
                    ep_err.append(float(last_err[i]))
                    ep_comm.append(float(cur_comm[i] / max(1, cur_len[i])))
                    cur_ret[i] = cur_succ[i] = cur_lift[i] = cur_comm[i] = 0.0
                    cur_len[i] = 0

    if own:
        envs.close()
    model.train()
    res = {
        "eval_return": float(np.mean(ep_ret)),
        "eval_success": float(np.mean(ep_succ)),
        "eval_lift": float(np.mean(ep_lift)),
        "eval_err_cm": float(np.mean(ep_err)),
        "eval_comm": float(np.mean(ep_comm)),
    }
    if gate_sum is not None and gate_steps > 0:
        res["gate_rates"] = (gate_sum / gate_steps).tolist()
    return res


def train_lp_job(cfg: Dict) -> Dict:
    torch.set_num_threads(1)
    method = cfg["method"]
    label = cfg["label"]
    seed = cfg["seed"]
    total_timesteps = cfg["total_timesteps"]
    local_reward = cfg.get("local_reward", False)
    comm_budget_frac = cfg.get("comm_budget_frac", None)
    ckpt_path = cfg["ckpt_path"]
    eval_every = cfg.get("eval_every", 50_000)

    num_envs = 8
    num_steps = 128
    lr = 5e-4
    gamma = 0.99
    gae_lambda = 0.95
    update_epochs = 5
    num_minibatches = 4
    clip_coef = 0.2
    ent_coef = 0.002
    gate_ent_coef = 0.005
    vf_coef = 0.5
    max_grad_norm = 0.5
    lambda_lr = 0.06
    cmdp_warmup = 60_000

    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    slicer = PickPlaceSlicer(device=device)
    model = build_agent(method, slicer, device=device, local_reward=local_reward)
    # Calm exploration std (-1.25 -> std=0.286) so smooth 0.80/0.20 filter preserves grasps during rollouts
    with torch.no_grad():
        model.log_std.fill_(-1.25)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    use_cmdp = bool(model.use_gate and comm_budget_frac is not None)
    max_comm = float(model.msg_capacity())
    target_comm = float(comm_budget_frac * max_comm) if use_cmdp else max_comm
    lam_comm = 0.0

    envs = make_lp_vec_env(num_envs, seed=seed * 100, eval_mode=False)
    eval_envs = make_lp_vec_env(8, seed=777, eval_mode=True)
    obs_np, _ = envs.reset(seed=seed * 100)
    next_obs = torch.as_tensor(obs_np, dtype=torch.float32)
    next_done = torch.zeros(num_envs)

    batch_size = num_envs * num_steps
    minibatch_size = batch_size // num_minibatches
    num_updates = max(1, total_timesteps // batch_size)
    c_out = 1 if model.is_central else model.critic_out_dim

    act_to_agent = torch.zeros(30, dtype=torch.long)
    if c_out > 1:
        for i, ix in enumerate(slicer.act_idx_t):
            act_to_agent[ix] = i

    b_obs = torch.zeros((num_steps, num_envs, slicer.global_dim))
    b_act = torch.zeros((num_steps, num_envs, 30))
    b_logp = torch.zeros((num_steps, num_envs, 30))
    b_rew = torch.zeros((num_steps, num_envs, c_out))
    b_done = torch.zeros((num_steps, num_envs))
    b_val = torch.zeros((num_steps, num_envs, c_out))
    b_comm = torch.zeros((num_steps, num_envs))
    b_gact = torch.zeros((num_steps, num_envs, model.num_edges)) if model.use_gate else None
    b_glogp = torch.zeros((num_steps, num_envs)) if model.use_gate else None

    logs: List[Dict] = []
    global_step = 0
    best_score = -1e9
    t0 = time.time()

    ev = evaluate_lp(model, slicer, n_episodes=24, seed=777, envs=eval_envs)
    logs.append(dict(method=label, seed=seed, step=0, ** {k: v for k, v in ev.items() if k != "gate_rates"}, lam_comm=0.0, sps=0.0))
    next_eval = eval_every

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = lr * max(0.15, frac)

        for step in range(num_steps):
            global_step += num_envs
            b_obs[step] = next_obs
            b_done[step] = next_done
            loc = slicer.slice_obs(next_obs)
            if model.is_central:
                model.obs_rms.update(next_obs)
            else:
                model.update_rms(next_obs, loc)

            with torch.no_grad():
                out = model.get_action_and_value(next_obs, loc, deterministic=False)
                b_act[step] = out["action"]
                b_logp[step] = out["logp_per_act"]
                b_val[step] = out["value"]
                b_comm[step] = out["comm_cost"]
                if model.use_gate:
                    b_gact[step] = out["gate_action"]
                    b_glogp[step] = out["gate_logp"]

            act_env = out["action"].clamp(-1.0, 1.0).numpy()
            obs_np, rew_np, term_np, trunc_np, infos = envs.step(act_env)
            done_np = np.logical_or(term_np, trunc_np)
            next_obs = torch.as_tensor(obs_np, dtype=torch.float32)
            next_done = torch.as_tensor(done_np, dtype=torch.float32)

            if c_out == 1:
                step_r = torch.as_tensor(rew_np, dtype=torch.float32).unsqueeze(1)
            else:
                step_r = torch.as_tensor(infos["local_rewards"], dtype=torch.float32)

            if use_cmdp and max_comm > 0 and lam_comm > 0:
                norm_c = (b_comm[step] / max_comm).unsqueeze(1)
                step_r = step_r - lam_comm * norm_c
            b_rew[step] = step_r

        if use_cmdp and max_comm > 0 and global_step >= cmdp_warmup:
            mean_c_norm = float(b_comm.mean().item()) / max_comm
            target_c_norm = target_comm / max_comm
            lam_comm = float(np.clip(lam_comm + lambda_lr * (mean_c_norm - target_c_norm), 0.0, 3.0))

        with torch.no_grad():
            next_val = model.get_value(next_obs)
            b_adv = torch.zeros_like(b_rew)
            last_gae = torch.zeros((num_envs, c_out))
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
        f_act = b_act.reshape(-1, 30)
        f_logp = b_logp.reshape(-1, 30)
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
                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean(dim=0, keepdim=True)) / (mb_adv.std(dim=0, keepdim=True) + 1e-8)
                adv_30 = mb_adv.expand(-1, 30) if c_out == 1 else mb_adv[:, act_to_agent]

                ratio = torch.clamp(out["logp_per_act"] - f_logp[mb], -5.0, 5.0).exp()
                pg_loss = torch.max(-adv_30 * ratio, -adv_30 * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()

                gate_loss = torch.tensor(0.0)
                gate_ent = torch.tensor(0.0)
                if model.use_gate:
                    t_adv = f_adv[mb].mean(dim=1)
                    t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
                    gr = torch.clamp(out["gate_logp"] - f_glogp[mb], -5.0, 5.0).exp()
                    gate_loss = torch.max(-t_adv * gr, -t_adv * torch.clamp(gr, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                    if use_cmdp and lam_comm > 0 and out["gate_probs"] is not None:
                        gate_loss = gate_loss + 0.08 * lam_comm * out["gate_probs"].mean()
                    gate_ent = out["gate_entropy"].mean()

                v_loss = 0.5 * ((out["value"] - f_ret[mb]) ** 2).mean()
                loss = pg_loss + gate_loss + vf_coef * v_loss - ent_coef * out["entropy"].mean() - gate_ent_coef * gate_ent
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if global_step >= next_eval or update == num_updates:
            sps = global_step / max(1e-3, time.time() - t0)
            ev = evaluate_lp(model, slicer, n_episodes=24, seed=777, envs=eval_envs)
            row = dict(method=label, seed=seed, step=global_step,
                       **{k: v for k, v in ev.items() if k != "gate_rates"},
                       lam_comm=round(lam_comm, 3), sps=round(sps, 1))
            logs.append(row)
            # Save best checkpoint prioritizing placement success + return
            score = ev["eval_success"] * 500.0 + ev["eval_lift"] * 100.0 + ev["eval_return"]
            if ckpt_path and (score >= best_score or update == num_updates):
                if score >= best_score:
                    best_score = score
                torch.save({
                    "model": model.state_dict(), "method": method, "label": label, "seed": seed,
                    "local_reward": local_reward, "step": global_step, "eval": ev,
                    "edges": getattr(model, "edges", []), "agent_names": slicer.agent_names,
                }, ckpt_path)
            print(
                f"[LP|{label:19s}|s{seed}] step={global_step:6d} ret={ev['eval_return']:7.1f} "
                f"lift={ev['eval_lift']*100:5.1f}% succ={ev['eval_success']*100:5.1f}% "
                f"err={ev['eval_err_cm']:4.1f}cm comm={ev['eval_comm']:4.1f} sps={sps:.0f}",
                flush=True,
            )
            next_eval += eval_every

    envs.close()
    eval_envs.close()
    return {"logs": logs, "final_eval": logs[-1], "gate_rates": ev.get("gate_rates", None)}


def build_lp_jobs(mode: str, seeds: List[int]) -> List[Dict]:
    jobs: List[Dict] = []

    def add(method, label=None, steps=500_000, local_reward=False, comm_budget_frac=None, eval_every=50_000):
        lbl = label or method
        for sd in seeds:
            jobs.append(dict(
                method=method, label=lbl, seed=sd, total_timesteps=steps,
                local_reward=local_reward, comm_budget_frac=comm_budget_frac,
                eval_every=eval_every,
                ckpt_path=os.path.join(CKPT_DIR, f"LP_{lbl}_s{sd}.pt"),
            ))

    if mode == "calibrate":
        add("zhuge_liang", steps=300_000, local_reward=False)
        add("cobblers_blind", steps=300_000, local_reward=True)
        add("cobblers_anat", steps=300_000, local_reward=True)
        return jobs

    # Full 6-method x 3-seed comparison
    add("zhuge_liang", steps=500_000, local_reward=False)
    add("zhuge_small", steps=500_000, local_reward=False)
    add("cobblers_blind", steps=500_000, local_reward=True)
    add("cobblers_anat", label="cobblers_anat_teamR", steps=500_000, local_reward=False)
    add("cobblers_gated", label="cobblers_gated_C40", steps=500_000, local_reward=True, comm_budget_frac=0.40)
    add("cobblers_anat", steps=500_000, local_reward=True)
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="calibrate", choices=["calibrate", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    seeds = args.seeds if args.seeds is not None else ([0] if args.mode == "calibrate" else [0, 1, 2])
    jobs = build_lp_jobs(args.mode, seeds)

    csv_path = os.path.join(RES_DIR, "cal_logs.csv" if args.mode == "calibrate" else "train_logs.csv")
    gate_path = os.path.join(RES_DIR, "gate_rates.json")

    if args.mode == "full" and os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        done_max = old_df.groupby(["method", "seed"])["step"].max().to_dict()
        rem = [j for j in jobs if done_max.get((j["label"], j["seed"]), 0) < int(j["total_timesteps"] * 0.95)]
        print(f"Skipping {len(jobs)-len(rem)} done jobs; {len(rem)} remaining.", flush=True)
        jobs = rem

    if not jobs:
        print("All LP jobs already completed!")
        sys.exit(0)

    print(f"=== Running LP mode={args.mode}, jobs={len(jobs)}, workers={args.workers} ===", flush=True)
    t0 = time.time()
    with Pool(processes=min(args.workers, len(jobs))) as pool:
        for idx, res in enumerate(pool.imap_unordered(train_lp_job, jobs), 1):
            df_new = pd.DataFrame(res["logs"])
            if os.path.exists(csv_path):
                df_old = pd.read_csv(csv_path)
                df_new = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=["method", "seed", "step"], keep="last")
            df_new.to_csv(csv_path, index=False)
            fin = res["final_eval"]
            if res.get("gate_rates") is not None:
                merged = {}
                if os.path.exists(gate_path):
                    with open(gate_path, "r", encoding="utf-8") as f:
                        merged = json.load(f)
                merged[f"LP_{fin['method']}_s{fin['seed']}"] = res["gate_rates"]
                with open(gate_path, "w", encoding="utf-8") as f:
                    json.dump(merged, f, indent=2)
            print(
                f">>> Done {idx}/{len(jobs)} ({fin['method']}|s{fin['seed']}) "
                f"lift={fin['eval_lift']*100:.1f}% succ={fin['eval_success']*100:.1f}% "
                f"err={fin['eval_err_cm']:.1f}cm ret={fin['eval_return']:.1f} elapsed={time.time()-t0:.0f}s",
                flush=True,
            )
    print(f"=== LP {args.mode} finished in {time.time()-t0:.1f}s ===", flush=True)
