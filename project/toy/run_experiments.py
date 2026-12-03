"""Run experiments E1-E5. Usage: python run_experiments.py --exp all [--quick] [--workers 8]"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import analytic as an
from lq_env import get_partition

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "toy")
os.makedirs(RES, exist_ok=True)

E2_KAPPAS = [0.1, 1.0, 10.0]
E2_METHODS = ["central_big", "central_small", "dec_none", "dec_anat_k2", "dec_full_k2"]
E3_KAPPAS = list(np.logspace(-1.5, 1.5, 7))
E3_METHODS = ["central_big", "dec_none", "dec_anat_k1", "dec_anat_k2", "dec_anat_k4"]


def exp_e1():
    rows = []
    for kp in np.logspace(-2, 2, 25):
        fs = an.f_of_K(an.optimal_central(kp), kp)
        f0 = an.f_zero(kp)
        for part, topo in [("6agent", "none"), ("6agent", "anatomical"), ("6agent", "full"),
                           ("5agent", "none"), ("5agent", "anatomical")]:
            _, f = an.optimal_masked(kp, topo, part)
            rows.append(dict(kappa=kp, partition=part, topo=topo, f=f, f_star=fs, f0=f0,
                             gap=f - fs, regret=(f - fs) / (f0 - fs)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "E1_analytic.csv"), index=False)
    # checks from the plan
    g = df[(df.partition == "6agent") & (df.topo == "none")].sort_values("kappa")
    assert (np.diff(g.gap.values) > -1e-12).all(), "none-topology coordination gap must grow with kappa"
    assert g.gap.values[0] < 1e-2, "gap must vanish as kappa->0"
    assert df[(df.partition == "6agent") & (df.topo == "full")].gap.abs().max() < 1e-6
    print("E1 done; asserts passed")
    return df


def e23_jobs(iters, seeds):
    jobs = {}
    for kp in E2_KAPPAS:
        for m in E2_METHODS:
            for sd in seeds:
                jobs[(m, round(kp, 6), sd)] = dict(method=m, kappa=float(kp), seed=sd, iters=iters,
                                                    fault=(abs(kp - 1.0) < 1e-9))
    for kp in E3_KAPPAS:
        for m in E3_METHODS:
            for sd in seeds:
                key = (m, round(float(kp), 6), sd)
                if key not in jobs:
                    jobs[key] = dict(method=m, kappa=float(kp), seed=sd, iters=iters, fault=False)
    return list(jobs.values())


def _run(cfg):
    from train import run_job
    return run_job(cfg)


def exp_train(iters, seeds, workers):
    jobs = e23_jobs(iters, seeds)
    # heavy jobs first for balance
    print("training jobs:", len(jobs), flush=True)
    rows, frows = [], []
    t0 = time.time()
    with Pool(workers) as pool:
        for n, out in enumerate(pool.imap_unordered(_run, jobs), 1):
            rows += out["rows"]
            frows += out["fault_rows"]
            if n % 5 == 0 or n == len(jobs):
                print("  done %d/%d  %.0fs" % (n, len(jobs), time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "train_rows.csv"), index=False)
    pd.DataFrame(frows).to_csv(os.path.join(RES, "fault_rows.csv"), index=False)


def exp_e5():
    from policies import build_policy, parse_method
    rows = []
    for m in ["central_big", "central_small", "dec_none", "dec_anat_k1", "dec_anat_k2", "dec_anat_k4",
              "dec_full_k2"]:
        pol = build_policy(m)
        ap = pol.agent_params()
        kind, topo, k = parse_method(m)
        edges = an.n_directed_edges(topo) if topo else 0
        rows.append(dict(method=m, total_params=sum(ap), total_flops=2 * sum(ap),
                         latency_flops_parallel=2 * max(ap), n_agents=len(ap),
                         msg_dims_per_step=k * edges if kind == "dec" else 0))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "E5_compute_table.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    iters = 200 if args.quick else 1500
    seeds = [0] if args.quick else [0, 1, 2]
    if args.exp in ("E1", "all"):
        exp_e1()
    if args.exp in ("E5", "all"):
        exp_e5()
    if args.exp in ("E2", "E3", "E4", "all"):
        exp_train(iters, seeds, args.workers)
    import plots
    plots.make_all(iters)
