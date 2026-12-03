from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analytic as an

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "toy")
plt.rcParams["axes.unicode_minus"] = False

LABEL = {"central_big": "central big (2x256)", "central_small": "central small (param-matched)",
         "dec_none": "5+1 agents, no comm", "dec_anat_k1": "anat comm k=1", "dec_anat_k2": "anat comm k=2",
         "dec_anat_k4": "anat comm k=4", "dec_full_k2": "full comm k=2"}
COL = {"central_big": "k", "central_small": "gray", "dec_none": "tab:red", "dec_anat_k2": "tab:blue",
       "dec_full_k2": "tab:green"}


def e1():
    df = pd.read_csv(os.path.join(RES, "E1_analytic.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for part, topo, st, c, lab in [("6agent", "none", "-", "tab:red", "none"),
                                   ("6agent", "anatomical", "-", "tab:blue", "anatomical graph"),
                                   ("6agent", "full", "-", "tab:green", "full (=centralised)"),
                                   ("5agent", "none", "--", "tab:red", "none, 5-agent (Little+Wrist merged)"),
                                   ("5agent", "anatomical", "--", "tab:blue", "anatomical, 5-agent")]:
        g = df[(df.partition == part) & (df.topo == topo)].sort_values("kappa")
        ax[0].plot(g.kappa, g.regret.clip(lower=1e-9), st, color=c, label=lab)
        ax[1].plot(g.kappa, g.gap.clip(lower=1e-9), st, color=c, label=lab)
    for a, yl in zip(ax, ["normalised coordination loss (f-f*)/(f0-f*)", "absolute coordination loss f-f*"]):
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("coupling strength kappa"); a.set_ylabel(yl)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("E1: analytic optimal linear policy under information structures")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "E1_analytic_coordination_loss.png"), dpi=140)
    plt.close(fig)


def e2(df):
    ks = [0.1, 1.0, 10.0]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, kp in zip(axs, ks):
        for m in ["central_big", "central_small", "dec_none", "dec_anat_k2", "dec_full_k2"]:
            g = df[(df.method == m) & (np.isclose(df.kappa, kp)) & (df.samples > 0)]
            if g.empty:
                continue
            p = g.groupby("samples").regret.agg(["mean", "std"]).fillna(0)
            ax.plot(p.index, p["mean"], color=COL[m], label=LABEL[m])
            ax.fill_between(p.index, p["mean"] - p["std"], p["mean"] + p["std"], color=COL[m], alpha=0.15)
        for topo, c in [("none", "tab:red"), ("anatomical", "tab:blue")]:
            _, f = an.optimal_masked(kp, topo)
            ax.axhline(an.regret_norm(f, kp), color=c, ls=":", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title("kappa=%g (dotted: analytic floor none/anat)" % kp, fontsize=9)
        ax.set_xlabel("environment samples"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("normalised regret"); axs[0].legend(fontsize=7)
    fig.suptitle("E2: learning curves (mean +- std over seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "E2_learning_curves.png"), dpi=140)
    plt.close(fig)


def _final(df, m, kp, it):
    g = df[(df.method == m) & np.isclose(df.kappa, kp) & (df.iter == it)]
    return g.regret.mean(), g.f.mean()


def _heat(ax, M, xl, yl, title, xt, yt):
    v = np.nanmax(np.abs(M)) or 1
    im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v, aspect="auto", origin="lower")
    ax.set_xticks(range(len(xt))); ax.set_xticklabels(xt, fontsize=8)
    ax.set_yticks(range(len(yt))); ax.set_yticklabels(yt, fontsize=8)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "%.3f" % M[i, j], ha="center", va="center", fontsize=6)
    return im


def e3(df, iters):
    kps = sorted(df[df.method == "central_big"].kappa.unique())
    kps = [k for k in kps if any(np.isclose(k, x) for x in np.logspace(-1.5, 1.5, 7))]
    ckpts = [int(round(iters / 6)), int(round(iters / 2)), iters]
    nets = ["dec_none", "dec_anat_k1", "dec_anat_k2", "dec_anat_k4"]
    kvals = [0, 1, 2, 4]
    xt = ["%.2g" % k for k in kps]
    # main heatmap
    M = np.array([[_final(df, "central_big", kp, iters)[0] - _final(df, m, kp, iters)[0] for kp in kps] for m in nets])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = _heat(ax, M, "coupling kappa", "message dim k (anatomical graph)",
               "E3: regret(central big) - regret(network)   [blue>0 : network wins], budget=%d iters" % iters,
               xt, ["k=%d" % k for k in kvals])
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(os.path.join(RES, "E3_phase_kappa_k.png"), dpi=140); plt.close(fig)
    # kappa vs budget, best k
    M2 = np.array([[_final(df, "central_big", kp, c)[0] - min(_final(df, m, kp, c)[0] for m in nets) for kp in kps]
                   for c in ckpts])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = _heat(ax, M2, "coupling kappa", "sample budget (iters x 512)",
               "E3b: regret(central big) - regret(best network over k)", xt, [str(c * 512) for c in ckpts])
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(os.path.join(RES, "E3_phase_kappa_budget.png"), dpi=140); plt.close(fig)
    # lambda map: net score = -f - lam*bits
    lams = np.linspace(0, 0.1, 11)
    bits = {m: kv * an.n_directed_edges("anatomical") if kv else 0 for m, kv in zip(nets, kvals)}
    M3 = np.zeros((len(lams), len(kps)))
    for a, lam in enumerate(lams):
        for b, kp in enumerate(kps):
            fb = _final(df, "central_big", kp, iters)[1]
            best = max(-_final(df, m, kp, iters)[1] - lam * bits[m] for m in nets)
            M3[a, b] = best - (-fb)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = _heat(ax, M3, "coupling kappa", "price per message dim lambda",
               "E3c: net score(best network) - score(central big)  [blue>0: network wins]", xt,
               ["%.2f" % l for l in lams])
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(os.path.join(RES, "E3_phase_kappa_lambda.png"), dpi=140); plt.close(fig)
    pd.DataFrame(M, index=["k=%d" % k for k in kvals], columns=xt).to_csv(os.path.join(RES, "E3_table_kappa_k.csv"))
    pd.DataFrame(M3, index=["%.3f" % l for l in lams], columns=xt).to_csv(os.path.join(RES, "E3_table_kappa_lambda.csv"))


def e4():
    p = os.path.join(RES, "fault_rows.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    ms = ["central_big", "central_small", "dec_none", "dec_anat_k2", "dec_full_k2"]
    agents = ["Thumb", "Index", "Middle", "Ring", "Little", "Wrist"]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.16
    for i, m in enumerate(ms):
        g = df[df.method == m].groupby("agent").delta.mean().reindex(agents)
        ax.bar(np.arange(6) + i * w, g.values, w, color=COL[m], label=LABEL[m])
    ax.set_xticks(np.arange(6) + 2 * w); ax.set_xticklabels(agents)
    ax.set_ylabel("increase in cost f when sensor j is zeroed"); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
    ax.set_title("E4: robustness to losing one finger's observation (kappa=1)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "E4_robustness.png"), dpi=140); plt.close(fig)
    t = df.groupby(["method", "agent"]).delta.mean().unstack().reindex(ms)[agents]
    t["mean"] = t.mean(1)
    t.to_csv(os.path.join(RES, "E4_table.csv"))


def make_all(iters):
    e1()
    p = os.path.join(RES, "train_rows.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        e2(df)
        e3(df, iters)
        e4()
    print("plots written to", RES)
