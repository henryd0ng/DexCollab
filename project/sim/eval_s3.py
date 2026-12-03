"""S3 Multi-metric evaluation suite on trained MuJoCo checkpoints:
1. Compute, parameter count & measured single-step inference latency table (S3_compute_table.csv)
2. Single-finger joint-lock fault isolation test on L1 (S3_fault_isolation.csv)
   - Locks one finger's actuators to 0.0 and measures degradation on the OTHER 4 HEALTHY fingers!
3. Thumb morphology perturbation modular fine-tuning on L1 (S3_adaptation.csv)
   - Applies gain=-0.7, bias=0.2 to Thumb actuators; compares fine-tuning ONLY Thumb (~5k params)
     in mappo_anat / mappo_none vs full fine-tuning central_big (~155k params) over 40k steps.
4. Policy rollout GIFs for L1, L1.5, L2 (results/sim/policy_L1.gif, policy_L1.5.gif, policy_L2.gif).
"""
from __future__ import annotations

import os
import sys
import time
import json
from typing import Dict, List

import imageio
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.tasks import FlatHandWrapper
from sim.marl_wrapper import BatchFingerSlicer
from algos.networks import build_agent, count_params
from algos.ppo_trainer import evaluate_policy, train_ppo

RES_DIR = os.path.join(ROOT, "results", "sim")
CKPT_DIR = os.path.join(RES_DIR, "ckpts")


def load_ckpt(ckpt_path: str, device: torch.device = torch.device("cpu")):
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    slicer = BatchFingerSlicer(sd["task"], partition=sd["partition"], device=device)
    model = build_agent(sd["method"], slicer, device=device, local_reward=sd.get("local_reward", False))
    model.load_state_dict(sd["model"])
    model.eval()
    return model, slicer, sd


def eval_compute_table():
    """Measure exact actor params, FLOPs (total & parallel max-agent), and real CPU single-step latency."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    slicer = BatchFingerSlicer("L1.5", partition="6agent", device=device)
    methods = [
        ("central_big", "6agent"),
        ("central_small", "6agent"),
        ("mappo_none", "6agent"),
        ("mappo_gated_C25", "6agent"),
        ("mappo_gated_C50", "6agent"),
        ("mappo_anat", "6agent"),
        ("mappo_full", "6agent"),
        ("mappo_anat_share3f", "6agent"),
        ("mappo_anat_5agent", "5agent"),
    ]
    rows = []
    for m, part in methods:
        sl = BatchFingerSlicer("L1.5", partition=part, device=device)
        m_key = "mappo_gated" if m.startswith("mappo_gated") else m
        model = build_agent(m_key, sl, device=device)
        model.eval()
        per_a = model.actor_params_per_agent()
        tot_p = model.total_unique_actor_params() if hasattr(model, "total_unique_actor_params") else sum(per_a)
        max_p = max(per_a)

        # Measure real wall-clock single-step inference latency (ms)
        x = torch.randn(1, sl.global_dim)
        loc = sl.slice_obs(x)
        with torch.no_grad():
            for _ in range(50):
                model.get_action_and_value(x, loc, deterministic=True)
            t0 = time.perf_counter()
            for _ in range(500):
                model.get_action_and_value(x, loc, deterministic=True)
            ms_total = (time.perf_counter() - t0) * 1000.0 / 500.0

        # For decentralized methods, measure max single-agent actor latency (parallel execution bound)
        if not model.is_central:
            # Measure largest agent MLP forward
            largest_i = int(np.argmax(per_a))
            if model.share_3f and sl.agent_names[largest_i] in model.shared_3f_names:
                net = model.shared_3f_actor
                in_d = net[0].in_features
            else:
                net = model.actors[largest_i]
                in_d = net[0].in_features
            z = torch.randn(1, in_d)
            with torch.no_grad():
                for _ in range(50):
                    net(z)
                t0 = time.perf_counter()
                for _ in range(500):
                    net(z)
                ms_parallel = (time.perf_counter() - t0) * 1000.0 / 500.0
        else:
            ms_parallel = ms_total

        cap = model.msg_capacity()
        if m == "mappo_gated_C25":
            cap_str = f"<= {int(0.25 * cap)} (max {cap})"
        elif m == "mappo_gated_C50":
            cap_str = f"<= {int(0.50 * cap)} (max {cap})"
        else:
            cap_str = str(cap)

        rows.append(dict(
            method=m,
            n_agents=len(per_a),
            total_actor_params=tot_p,
            max_agent_params=max_p,
            total_flops_est=2 * tot_p,
            parallel_flops_est=2 * max_p,
            latency_serial_ms=round(ms_total, 4),
            latency_parallel_ms=round(ms_parallel, 4),
            comm_dims_per_step=cap_str,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "S3_compute_table.csv"), index=False)
    print("=== S3 Compute Table ===")
    print(df.to_string(index=False), flush=True)


def eval_fault_isolation(seeds=(0, 1)):
    """Lock each finger's actuators to 0.0 on L1 and measure:
    - total_delta_mm: increase in mean error across all 5 fingers
    - healthy_delta_mm: increase in mean error ONLY on the 4 OTHER healthy fingers (cross-contamination!)
    """
    methods = ["central_big", "central_small", "mappo_none", "mappo_gated_C50", "mappo_anat"]
    fingers = ["Thumb", "Index", "Middle", "Ring", "Little"]
    # Map finger name -> index in per_tip_mm (which is [FF=0, MF=1, RF=2, LF=3, TH=4])
    tip_pos = {"Index": 0, "Middle": 1, "Ring": 2, "Little": 3, "Thumb": 4}

    rows = []
    for m in methods:
        for sd in seeds:
            ckpt = os.path.join(CKPT_DIR, f"L1_{m}_s{sd}.pt")
            if not os.path.exists(ckpt):
                print(f"[skip fault] missing {ckpt}")
                continue
            model, slicer, _ = load_ckpt(ckpt)
            base_ev = evaluate_policy(model, slicer, "L1", n_episodes=24, seed=1234)
            base_tips = np.array(base_ev["per_tip_mm"])  # (5,)

            for f_name in fingers:
                f_act_idx = slicer.act_idx_dict[f_name]
                fault_cfg = {"indices": f_act_idx, "mode": "lock"}
                ev_f = evaluate_policy(model, slicer, "L1", n_episodes=24, seed=1234, fault_cfg=fault_cfg)
                bad_tips = np.array(ev_f["per_tip_mm"])
                fi = tip_pos[f_name]
                healthy_mask = [k for k in range(5) if k != fi]
                rows.append(dict(
                    method=m,
                    seed=sd,
                    locked_finger=f_name,
                    base_all_mm=float(base_tips.mean()),
                    fault_all_mm=float(bad_tips.mean()),
                    delta_all_mm=float(bad_tips.mean() - base_tips.mean()),
                    base_healthy_mm=float(base_tips[healthy_mask].mean()),
                    fault_healthy_mm=float(bad_tips[healthy_mask].mean()),
                    delta_healthy_mm=float(bad_tips[healthy_mask].mean() - base_tips[healthy_mask].mean()),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "S3_fault_isolation.csv"), index=False)
    print("=== S3 Fault Isolation (delta_healthy_mm, lower = better isolation) ===")
    if not df.empty:
        print(df.groupby("method")[["base_all_mm", "delta_all_mm", "delta_healthy_mm"]].mean().round(2), flush=True)


def eval_modular_adaptation(seeds=(0, 1)):
    """Perturb Thumb actuators (gain=-0.7, bias=0.2) on L1 and adapt for 40k steps:
    - central_big: full fine-tuning (~155k params)
    - mappo_none (modular): freeze 5 agents, fine-tune ONLY Thumb (~5k params)
    - mappo_anat (modular): freeze 5 agents, fine-tune ONLY Thumb (~5k params)
    """
    sl_probe = BatchFingerSlicer("L1", partition="6agent")
    thumb_act_idx = sl_probe.act_idx_dict["Thumb"]
    morph_cfg = {"indices": thumb_act_idx, "gain": -0.7, "bias": 0.2}

    configs = [
        ("central_big", "central_big_full_ft", None, False),
        ("mappo_none", "mappo_none_thumb_only", "Thumb", True),
        ("mappo_anat", "mappo_anat_thumb_only", "Thumb", True),
    ]
    all_rows = []
    for base_m, adapt_lbl, freeze_ex, loc_r in configs:
        for sd in seeds:
            ckpt = os.path.join(CKPT_DIR, f"L1_{base_m}_s{sd}.pt")
            if not os.path.exists(ckpt):
                print(f"[skip adapt] missing {ckpt}")
                continue
            res = train_ppo(
                task_name="L1",
                method=base_m,
                label=adapt_lbl,
                seed=sd + 10,
                total_timesteps=40_000,
                num_envs=8,
                num_steps=128,
                lr=5e-4,
                update_epochs=5,
                num_minibatches=4,
                partition="6agent",
                local_reward=loc_r,
                eval_every=8_000,
                resume_ckpt=ckpt,
                freeze_except=freeze_ex,
                morph_cfg=morph_cfg,
                async_vec=False,
                device_str="cpu",
            )
            all_rows.extend(res["logs"])
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RES_DIR, "S3_adaptation.csv"), index=False)
    print("=== S3 Modular Adaptation finished ===", flush=True)


def export_policy_gifs():
    """Export visual rollout GIFs and keyframe PNGs for best policies on L1, L1.5, L2, and Flagship LC."""
    targets = [
        ("L1", "mappo_anat", 0, 50),
        ("L1.5", "mappo_gated_C50", 0, 50),
        ("L2", "mappo_anat", 0, 100),
        ("LC", "cobblers_blind", 0, 50),
        ("LC", "zhuge_liang", 0, 50),
        ("LC", "cobblers_anat", 0, 50),
        ("LC", "cobblers_gated_C40", 0, 50),
    ]
    for task, m, sd, max_steps in targets:
        ckpt = os.path.join(CKPT_DIR, f"{task}_{m}_s{sd}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip gif] missing {ckpt}")
            continue
        model, slicer, _ = load_ckpt(ckpt)
        env = FlatHandWrapper(task, render_mode="rgb_array")
        obs, _ = env.reset(seed=42)
        frames = []
        tot_r = 0.0
        for t in range(max_steps):
            try:
                fr = env.render()
                if fr is not None:
                    frames.append(fr)
            except Exception as ex:
                print(f"render failed for {task}: {ex}")
                break
            with torch.no_grad():
                ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                loc = slicer.slice_obs(ot)
                out = model.get_action_and_value(ot, loc, deterministic=True)
                act = out["action"].clamp(-1.0, 1.0).squeeze(0).numpy()
            obs, r, term, trunc, _ = env.step(act)
            tot_r += r
            if term or trunc:
                break
        env.close()
        if frames:
            gif_p = os.path.join(RES_DIR, f"policy_{task}_{m}.gif")
            png_p = os.path.join(RES_DIR, f"policy_{task}_{m}_mid.png")
            imageio.mimsave(gif_p, frames, fps=15)
            imageio.imwrite(png_p, frames[len(frames) // 2])
            print(f"Saved {gif_p} ({len(frames)} frames, ret={tot_r:.2f})", flush=True)


if __name__ == "__main__":
    eval_compute_table()
    eval_fault_isolation()
    eval_modular_adaptation()
    export_policy_gifs()
