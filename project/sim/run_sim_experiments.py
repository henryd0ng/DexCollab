"""Main runner for MuJoCo Shadow Hand experiments (S1 + S2).
Usage:
  python sim/run_sim_experiments.py --suite verify --workers 4
  python sim/run_sim_experiments.py --suite L1 --workers 4
  python sim/run_sim_experiments.py --suite L1.5 --workers 4
  python sim/run_sim_experiments.py --suite L2 --workers 4
  python sim/run_sim_experiments.py --suite all --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.ppo_trainer import train_ppo

RES_DIR = os.path.join(ROOT, "results", "sim")
CKPT_DIR = os.path.join(RES_DIR, "ckpts")
os.makedirs(CKPT_DIR, exist_ok=True)


def run_one_job(cfg: Dict) -> Dict:
    return train_ppo(**cfg)


def build_jobs(suite: str, seeds: List[int]) -> List[Dict]:
    jobs: List[Dict] = []

    def add(task, method, label=None, steps=300_000, partition="6agent", local_reward=False,
            comm_budget_frac=None, eval_every=60_000):
        lbl = label or method
        for sd in seeds:
            ckpt = os.path.join(CKPT_DIR, f"{task}_{lbl}_s{sd}.pt")
            jobs.append(dict(
                task_name=task,
                method=method,
                label=lbl,
                seed=sd,
                total_timesteps=steps,
                num_envs=8,
                num_steps=128,
                lr=5e-4,
                update_epochs=5,
                num_minibatches=4,
                partition=partition,
                local_reward=local_reward,
                comm_budget_frac=comm_budget_frac,
                lambda_lr=0.06,
                cmdp_warmup_steps=50_000,
                eval_every=eval_every,
                ckpt_path=ckpt,
                async_vec=False,
                device_str="cpu",
            ))

    if suite == "verify":
        add("L1", "central_big", steps=150_000, eval_every=50_000)
        add("L1", "mappo_anat", local_reward=True, steps=150_000, eval_every=50_000)
        add("L1.5", "mappo_none", steps=150_000, eval_every=50_000)
        add("L1.5", "mappo_gated", label="mappo_gated_C50", comm_budget_frac=0.5, steps=150_000, eval_every=50_000)
        return jobs

    if suite in ("L1", "all"):
        # S1: L1 HandReachDense-v3 (low kinematic coupling) + S2 ablations
        add("L1", "central_big", steps=300_000)
        add("L1", "central_small", steps=300_000)
        add("L1", "mappo_none", label="mappo_none_team", local_reward=False, steps=300_000)
        add("L1", "mappo_none", label="mappo_none", local_reward=True, steps=300_000)
        add("L1", "mappo_anat", label="mappo_anat", local_reward=True, steps=300_000)
        add("L1", "mappo_gated", label="mappo_gated_C50", local_reward=True, comm_budget_frac=0.5, steps=300_000)
        # S2 ablations
        add("L1", "mappo_anat_5agent", label="mappo_anat_5agent", partition="5agent", local_reward=True, steps=300_000)
        add("L1", "mappo_anat_share3f", label="mappo_anat_share3f", partition="6agent", local_reward=True, steps=300_000)

    if suite in ("L1.5", "all"):
        # S1: L1.5 HandThumbPinch-v0 (medium opposition coupling + asymmetric cue to Thumb)
        add("L1.5", "central_big", steps=300_000)
        add("L1.5", "central_small", steps=300_000)
        add("L1.5", "mappo_none", steps=300_000)
        add("L1.5", "mappo_gated", label="mappo_gated_C25", comm_budget_frac=0.25, steps=300_000)
        add("L1.5", "mappo_gated", label="mappo_gated_C50", comm_budget_frac=0.50, steps=300_000)
        add("L1.5", "mappo_anat", steps=300_000)
        add("L1.5", "mappo_full", steps=300_000)

    if suite in ("L2", "all"):
        # S1: L2 HandManipulateBlockRotateZDense-v1 (high contact coupling)
        add("L2", "central_big", steps=300_000)
        add("L2", "central_small", steps=300_000)
        add("L2", "mappo_none", steps=300_000)
        add("L2", "mappo_gated", label="mappo_gated_C50", comm_budget_frac=0.50, steps=300_000)
        add("L2", "mappo_anat", steps=300_000)

    if suite == "LC":
        # Flagship Task: Three Cobblers Outwit Zhuge Liang (ultra-tiny 2x32 cobblers vs 3x256 Zhuge Liang)
        add("LC", "zhuge_liang", steps=300_000)
        add("LC", "zhuge_small", steps=300_000)
        add("LC", "cobblers_blind", local_reward=True, steps=300_000)
        add("LC", "cobblers_gated", label="cobblers_gated_C40", local_reward=True, comm_budget_frac=0.40, steps=300_000)
        add("LC", "cobblers_anat", local_reward=True, steps=300_000)

    return jobs


def save_incremental(all_rows: List[Dict], gate_info: Dict, csv_path: str, gate_path: str):
    if all_rows:
        df = pd.DataFrame(all_rows)
        if os.path.exists(csv_path):
            old = pd.read_csv(csv_path)
            # Merge & deduplicate by (task, method, partition, seed, step)
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(subset=["task", "method", "partition", "seed", "step"], keep="last")
        df.to_csv(csv_path, index=False)
    if gate_info:
        merged = {}
        if os.path.exists(gate_path):
            with open(gate_path, "r", encoding="utf-8") as f:
                merged = json.load(f)
        merged.update(gate_info)
        with open(gate_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="verify", choices=["verify", "L1", "L1.5", "L2", "LC", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    seeds = args.seeds if args.seeds is not None else ([0] if args.suite == "verify" else ([0, 1, 2] if args.suite == "LC" else [0, 1]))
    jobs = build_jobs(args.suite, seeds)
    csv_path = os.path.join(RES_DIR, "verify_logs.csv" if args.suite == "verify" else "train_logs.csv")
    gate_path = os.path.join(RES_DIR, "gate_rates.json")

    # Skip already completed runs when resuming
    if args.suite != "verify" and os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        done_max = old_df.groupby(["task", "method", "seed"])["step"].max().to_dict()
        remaining = []
        for j in jobs:
            key = (j["task_name"], j["label"], j["seed"])
            if done_max.get(key, 0) >= int(j["total_timesteps"] * 0.95):
                continue
            remaining.append(j)
        print(f"Skipping {len(jobs) - len(remaining)} completed jobs; {len(remaining)} remaining.", flush=True)
        jobs = remaining

    if not jobs:
        print("All jobs already completed!", flush=True)
        sys.exit(0)

    print(f"=== Running suite={args.suite}, total jobs={len(jobs)}, workers={args.workers} ===", flush=True)

    t0 = time.time()
    all_rows: List[Dict] = []
    gate_info: Dict = {}

    with Pool(processes=min(args.workers, len(jobs))) as pool:
        for idx, res in enumerate(pool.imap_unordered(run_one_job, jobs), 1):
            all_rows.extend(res["logs"])
            fin = res["final_eval"]
            if res.get("gate_rates") is not None:
                key = f"{fin['task']}_{fin['method']}_s{fin['seed']}"
                gate_info[key] = res["gate_rates"]
            save_incremental(all_rows, gate_info, csv_path, gate_path)
            all_rows.clear()
            print(
                f">>> Completed {idx}/{len(jobs)} ({fin['task']}|{fin['method']}|s{fin['seed']}) "
                f"ret={fin['eval_return']:.2f} succ={fin['eval_success']:.3f} aux={fin['eval_aux']:.1f} "
                f"comm={fin['eval_comm']:.1f} elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    print(f"=== Suite {args.suite} finished in {time.time()-t0:.1f}s ===", flush=True)
