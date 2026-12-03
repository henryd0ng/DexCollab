"""Generate all publication-quality figures for the MuJoCo Shadow Hand experiments."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.finger_partition import directed_edges, get_partition_dicts

RES_DIR = os.path.join(ROOT, "results", "sim")
PLOT_DIR = os.path.join(RES_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)
plt.rcParams["axes.unicode_minus"] = False

STYLE = {
    "central_big":        ("Central Big (3x256)",       "k",           "-"),
    "central_small":      ("Central Small (param-eq)",  "gray",        "--"),
    "mappo_none_team":    ("6-Agent NoComm (Team R)",   "tab:brown",   ":"),
    "mappo_none":         ("6-Agent NoComm",            "tab:red",     "-"),
    "mappo_gated_C25":    ("6-Agent Gated CMDP 25%",    "tab:orange",  "-"),
    "mappo_gated_C50":    ("6-Agent Gated CMDP 50%",    "tab:purple",  "-"),
    "mappo_anat":         ("6-Agent Anat Comm",         "tab:blue",    "-"),
    "mappo_full":         ("6-Agent Full Comm",         "tab:green",   "--"),
    "mappo_anat_5agent":  ("5-Agent (Little+Wrist)",    "tab:cyan",    "-."),
    "mappo_anat_share3f": ("6-Agent Share-3F",          "tab:olive",   "-."),
}


def plot_learning_curves(df: pd.DataFrame):
    """S1: 3-panel learning curves for L1, L1.5, L2."""
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    configs = [
        ("L1", "eval_aux", "Terminal Mean Finger Err (mm, lower=better)",
         ["central_big", "central_small", "mappo_none_team", "mappo_none", "mappo_gated_C50", "mappo_anat"]),
        ("L1.5", "eval_return", "Episode Dense Return (higher=better)",
         ["central_big", "central_small", "mappo_none", "mappo_gated_C25", "mappo_gated_C50", "mappo_anat", "mappo_full"]),
        ("L2", "eval_return", "Episode Dense Return (higher=better)",
         ["central_big", "central_small", "mappo_none", "mappo_gated_C50", "mappo_anat"]),
    ]
    titles = [
        "L1: HandReachDense (Low Coupling)",
        "L1.5: HandThumbPinch (Thumb Opposition + Asymmetric Cue)",
        "L2: BlockRotateZDense (High Contact Coupling)",
    ]
    for ax, (task, col, ylabel, methods), title in zip(axs, configs, titles):
        sub = df[df["task"] == task]
        for m in methods:
            g = sub[sub["method"] == m]
            if g.empty:
                continue
            p = g.groupby("step")[col].agg(["mean", "std"]).fillna(0)
            lab, c, ls = STYLE.get(m, (m, "tab:blue", "-"))
            ax.plot(p.index / 1000.0, p["mean"], color=c, ls=ls, lw=1.8, label=lab)
            ax.fill_between(p.index / 1000.0, p["mean"] - p["std"], p["mean"] + p["std"], color=c, alpha=0.14)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Environment Steps (k)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("S1: Heterogeneous Finger Network vs. Centralized Policy across Coupling Ladder", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "S1_learning_curves.png"), dpi=150)
    plt.close(fig)


def plot_l1_ablations(df: pd.DataFrame):
    """S2: Partition (5agent vs 6agent) & Weight-sharing (share3f vs independent) ablations on L1."""
    sub = df[df["task"] == "L1"]
    methods = ["mappo_anat", "mappo_anat_5agent", "mappo_anat_share3f", "mappo_none", "mappo_none_team", "central_big"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, ylabel in zip(axs, ["eval_return", "eval_aux"], ["Episode Return (higher=better)", "Terminal Mean Finger Err (mm)"]):
        for m in methods:
            g = sub[sub["method"] == m]
            if g.empty:
                continue
            p = g.groupby("step")[col].agg(["mean", "std"]).fillna(0)
            lab, c, ls = STYLE.get(m, (m, "tab:blue", "-"))
            ax.plot(p.index / 1000.0, p["mean"], color=c, ls=ls, lw=1.8, label=lab)
            ax.fill_between(p.index / 1000.0, p["mean"] - p["std"], p["mean"] + p["std"], color=c, alpha=0.14)
        ax.set_xlabel("Environment Steps (k)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("S2: Structural Ablations on HandReach (5-Agent vs 6-Agent, Share-3F, Local vs Team Reward)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "S2_ablations_L1.png"), dpi=150)
    plt.close(fig)


def plot_pareto_and_gates(df: pd.DataFrame):
    """S3: L1.5 Communication Pareto Frontier + Learned Gated Topology Heatmap."""
    sub = df[df["task"] == "L1.5"]
    if sub.empty:
        return
    # Take last step per (method, seed)
    last = sub.sort_values("step").groupby(["method", "seed"]).tail(1)
    agg = last.groupby("method")[["eval_comm", "eval_return", "eval_success", "eval_aux"]].agg(["mean", "std"]).fillna(0)

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5))
    # Panel 1: Comm vs Return / Pinch Err Pareto
    ax = axs[0]
    net_methods = ["mappo_none", "mappo_gated_C25", "mappo_gated_C50", "mappo_anat", "mappo_full"]
    xs, ys, ystds, labs, cols = [], [], [], [], []
    for m in net_methods:
        if m not in agg.index:
            continue
        xs.append(agg.loc[m, ("eval_comm", "mean")])
        ys.append(agg.loc[m, ("eval_return", "mean")])
        ystds.append(agg.loc[m, ("eval_return", "std")])
        lab, c, _ = STYLE.get(m, (m, "tab:blue", "-"))
        labs.append(lab)
        cols.append(c)
    ax.plot(xs, ys, color="steelblue", ls=":", lw=1.2, alpha=0.7, zorder=1)
    for x, y, ys_e, lab, c in zip(xs, ys, ystds, labs, cols):
        ax.errorbar(x, y, yerr=ys_e, fmt="o", color=c, markersize=8, capsize=4, label=lab, zorder=3)
    if "central_big" in agg.index:
        ax.axhline(agg.loc["central_big", ("eval_return", "mean")], color="k", ls="--", lw=1.4, label="Central Big (3x256)")
    if "central_small" in agg.index:
        ax.axhline(agg.loc["central_small", ("eval_return", "mean")], color="gray", ls=":", lw=1.4, label="Central Small")
    ax.set_xlabel("Actual Communication Cost (msg dims / step)")
    ax.set_ylabel("L1.5 Episode Return (higher = better)")
    ax.set_title("Communication-Performance Pareto Frontier (L1.5)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel 2: Learned Gate Activation Matrix on L1.5 (mappo_gated_C50 / C25)
    ax2 = axs[1]
    gate_path = os.path.join(RES_DIR, "gate_rates.json")
    if os.path.exists(gate_path):
        with open(gate_path, "r", encoding="utf-8") as f:
            gdata = json.load(f)
        # Prefer C25 (stronger sparsity pressure) or C50
        keys = [k for k in gdata if k.startswith("L1.5_mappo_gated_C25")] or [k for k in gdata if k.startswith("L1.5_mappo_gated_C50")]
        if keys:
            rates = np.mean([gdata[k] for k in keys], axis=0)
            edges = directed_edges("anatomical", "6agent")
            names = list(get_partition_dicts("6agent")[0].keys())
            mat = np.full((6, 6), np.nan)
            for (j, i), r in zip(edges, rates):
                mat[j, i] = r  # row=sender j, col=receiver i
            cmap = plt.cm.YlGnBu.copy()
            cmap.set_bad(color="#eeeeee")
            im = ax2.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0)
            ax2.set_xticks(range(6)); ax2.set_xticklabels(names, rotation=30, fontsize=8.5)
            ax2.set_yticks(range(6)); ax2.set_yticklabels(names, fontsize=8.5)
            ax2.set_xlabel("Receiver Agent i")
            ax2.set_ylabel("Sender Agent j")
            tag = "C25 (25% Budget)" if "C25" in keys[0] else "C50 (50% Budget)"
            ax2.set_title(f"Learned Gate Open Rate on Anatomical Graph ({tag})")
            for (j, i), r in zip(edges, rates):
                ax2.text(i, j, f"{r:.2f}", ha="center", va="center", fontsize=8,
                         color=("white" if r > 0.55 else "black"))
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "S3_pareto_and_gates.png"), dpi=150)
    plt.close(fig)


def plot_fault_and_adaptation():
    """S3: Fault Isolation (Healthy-finger degradation) + Thumb Morphology Modular Fine-tuning."""
    fp = os.path.join(RES_DIR, "S3_fault_isolation.csv")
    ap = os.path.join(RES_DIR, "S3_adaptation.csv")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))

    # Panel 1: Fault isolation
    if os.path.exists(fp):
        fdf = pd.read_csv(fp)
        methods = ["central_big", "central_small", "mappo_none", "mappo_gated_C50", "mappo_anat"]
        fingers = ["Thumb", "Index", "Middle", "Ring", "Little"]
        w = 0.15
        for idx, m in enumerate(methods):
            g = fdf[fdf["method"] == m].groupby("locked_finger")["delta_healthy_mm"].mean().reindex(fingers)
            if g.isna().all():
                continue
            lab, c, _ = STYLE.get(m, (m, "tab:blue", "-"))
            axs[0].bar(np.arange(5) + idx * w, g.values, w, color=c, label=lab)
        axs[0].set_xticks(np.arange(5) + 2 * w)
        axs[0].set_xticklabels(fingers)
        axs[0].set_ylabel("Error Increase on 4 OTHER Healthy Fingers (mm)")
        axs[0].set_title("S3a: Fault Isolation under Single-Finger Actuator Lock (L1)")
        axs[0].grid(alpha=0.3, axis="y")
        axs[0].legend(fontsize=7.5)

    # Panel 2: Modular adaptation
    if os.path.exists(ap):
        adf = pd.read_csv(ap)
        amap = {
            "central_big_full_ft":   ("Central Big (Full FT, ~155k params)", "k", "-"),
            "mappo_none_thumb_only": ("6-Agent NoComm (Thumb-Only FT, ~5k params)", "tab:red", "-"),
            "mappo_anat_thumb_only": ("6-Agent Anat (Thumb-Only FT, ~5k params)", "tab:blue", "-"),
        }
        for m, (lab, c, ls) in amap.items():
            g = adf[adf["method"] == m]
            if g.empty:
                continue
            p = g.groupby("step")["eval_aux"].agg(["mean", "std"]).fillna(0)
            axs[1].plot(p.index / 1000.0, p["mean"], color=c, ls=ls, lw=2.0, label=lab)
            axs[1].fill_between(p.index / 1000.0, p["mean"] - p["std"], p["mean"] + p["std"], color=c, alpha=0.15)
        axs[1].set_xlabel("Adaptation Steps (k)")
        axs[1].set_ylabel("Terminal Mean Finger Err (mm, lower=better)")
        axs[1].set_title("S3b: Rapid Modular Adaptation to Thumb Actuator Perturbation")
        axs[1].grid(alpha=0.3)
        axs[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "S3_fault_and_adaptation.png"), dpi=150)
    plt.close(fig)


def plot_flagship_cobblers(df: pd.DataFrame):
    """Flagship 4-panel figure: 'Three Cobblers Outwit Zhuge Liang' (Task LC)."""
    sub = df[df["task"] == "LC"]
    if sub.empty:
        return
    cstyle = {
        "zhuge_liang":        ("Zhuge Liang (3x256, 158k params)",          "k",          "-"),
        "zhuge_small":        ("Zhuge Small (param-eq, 12k params)",        "gray",       "--"),
        "cobblers_blind":     ("Cobblers Blind (no comm, 1.8k/agent)",      "tab:red",    ":"),
        "cobblers_gated_C40": ("Cobblers Gated CMDP 40% (3.0k/agent)",      "tab:purple", "-"),
        "cobblers_anat":      ("Cobblers Anat Comm (2.3k/agent)",           "tab:blue",   "-"),
    }
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.0))

    # (a) Learning curve: Terminal Mean Caging Error (mm)
    ax = axs[0, 0]
    for m, (lab, c, ls) in cstyle.items():
        g = sub[sub["method"] == m]
        if g.empty:
            continue
        p = g.groupby("step")["eval_aux"].agg(["mean", "std"]).fillna(0)
        ax.plot(p.index / 1000.0, p["mean"], color=c, ls=ls, lw=2.2, label=lab)
        ax.fill_between(p.index / 1000.0, p["mean"] - p["std"], p["mean"] + p["std"], color=c, alpha=0.15)
    ax.set_title("(a) Precision Caging Error (lower = better)", fontsize=10.5)
    ax.set_xlabel("Environment Steps (k)")
    ax.set_ylabel("Terminal Mean Fingertip Error (mm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (b) Learning curve: Success Rate (<15mm tip & <10mm centroid)
    ax = axs[0, 1]
    for m, (lab, c, ls) in cstyle.items():
        g = sub[sub["method"] == m]
        if g.empty:
            continue
        p = g.groupby("step")["eval_success"].agg(["mean", "std"]).fillna(0)
        ax.plot(p.index / 1000.0, p["mean"] * 100.0, color=c, ls=ls, lw=2.2, label=lab)
        ax.fill_between(p.index / 1000.0, (p["mean"] - p["std"]) * 100.0, (p["mean"] + p["std"]) * 100.0, color=c, alpha=0.15)
    ax.set_title("(b) Force-Closure Caging Success Rate (%)", fontsize=10.5)
    ax.set_xlabel("Environment Steps (k)")
    ax.set_ylabel("Success Rate (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (c) Multi-metric normalized comparison bar chart (Cobblers Anat / Gated vs Zhuge Liang)
    ax = axs[1, 0]
    last = sub.sort_values("step").groupby(["method", "seed"]).tail(1)
    agg = last.groupby("method")[["eval_aux", "eval_return", "eval_success"]].mean()
    # Compare across 4 concrete metrics normalized to Zhuge Liang = 1.0 (higher = better)
    metrics = ["Precision\n(1/Err)", "Total Param\nEfficiency", "Max-Node\nCompute Eff.", "Return\nScore"]
    if "zhuge_liang" in agg.index:
        z_err = max(1e-3, agg.loc["zhuge_liang", "eval_aux"])
        z_ret = abs(agg.loc["zhuge_liang", "eval_return"])
        params_tot = {"zhuge_liang": 157736, "cobblers_blind": 9896, "cobblers_gated_C40": 15497, "cobblers_anat": 11990}
        params_max = {"zhuge_liang": 157736, "cobblers_blind": 1802, "cobblers_gated_C40": 3044, "cobblers_anat": 2336}
        show_m = ["zhuge_liang", "cobblers_blind", "cobblers_gated_C40", "cobblers_anat"]
        w = 0.19
        for idx, m in enumerate(show_m):
            if m not in agg.index:
                continue
            vals = [
                z_err / max(1e-3, agg.loc[m, "eval_aux"]),
                params_tot["zhuge_liang"] / params_tot[m],
                params_max["zhuge_liang"] / params_max[m],
                z_ret / max(1e-3, abs(agg.loc[m, "eval_return"])),
            ]
            lab, c, _ = cstyle[m]
            bars = ax.bar(np.arange(4) + idx * w, vals, w, color=c, label=lab.split(" (")[0])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v * 1.05, f"{v:.1f}x", ha="center", va="bottom", fontsize=7)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(4) + 1.5 * w)
        ax.set_xticklabels(metrics, fontsize=8.5)
        ax.set_ylabel("Advantage Multiplier vs. Zhuge Liang (log scale)")
        ax.set_title("(c) Multi-Metric Advantage (Zhuge Liang = 1.0x)", fontsize=10.5)
        ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.6)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)

    # (d) Learned Gate Activation Matrix on LC (cobblers_gated_C40)
    ax2 = axs[1, 1]
    gate_path = os.path.join(RES_DIR, "gate_rates.json")
    if os.path.exists(gate_path):
        with open(gate_path, "r", encoding="utf-8") as f:
            gdata = json.load(f)
        keys = [k for k in gdata if k.startswith("LC_cobblers_gated")]
        if keys:
            rates = np.mean([gdata[k] for k in keys], axis=0)
            edges = directed_edges("anatomical", "6agent")
            names = list(get_partition_dicts("6agent")[0].keys())
            mat = np.full((6, 6), np.nan)
            for (j, i), r in zip(edges, rates):
                mat[j, i] = r
            cmap = plt.cm.YlGnBu.copy()
            cmap.set_bad(color="#eeeeee")
            im = ax2.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0)
            ax2.set_xticks(range(6)); ax2.set_xticklabels(names, rotation=30, fontsize=8.5)
            ax2.set_yticks(range(6)); ax2.set_yticklabels(names, fontsize=8.5)
            ax2.set_xlabel("Receiver Agent i")
            ax2.set_ylabel("Sender Agent j")
            ax2.set_title("(d) Cobblers Learned Message Routing (Wrist->z, Thumb->x, Fingers->y)", fontsize=9.5)
            for (j, i), r in zip(edges, rates):
                ax2.text(i, j, f"{r:.2f}", ha="center", va="center", fontsize=8,
                         color=("white" if r > 0.55 else "black"))
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle("Flagship Task LC: Three Cobblers (6 x ~2k Params + Sparse Comm) Outwit Zhuge Liang (158k Params)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "Flagship_Cobblers_vs_Zhuge.png"), dpi=160)
    plt.close(fig)


def make_all():
    csv_p = os.path.join(RES_DIR, "train_logs.csv")
    if os.path.exists(csv_p):
        df = pd.read_csv(csv_p)
        plot_learning_curves(df)
        plot_l1_ablations(df)
        plot_pareto_and_gates(df)
        plot_flagship_cobblers(df)
    plot_fault_and_adaptation()
    print("All MuJoCo plots saved to", PLOT_DIR)


if __name__ == "__main__":
    make_all()
