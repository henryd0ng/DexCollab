"""Report figures computed from logged holdouts, validation curves, probes and native RGB."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

MODELS = ("monolithic_mlp", "full_graph", "palm_star", "thumb_star", "adjacent_chain", "no_comm")
NAMES = ("Monolithic", "Full graph", "Palm star", "Thumb star", "Chain", "No comm.")
COLORS = ("#353a42", "#285d9c", "#429377", "#da722c", "#9872ad", "#ad4856")
MARKERS = ("D", "o", "s", "^", "P", "X")
NODE_NAMES = {
    "thumb": "Thumb",
    "ff": "Index",
    "mf": "Middle",
    "rf": "Ring",
    "lf": "Little",
    "palm_wrist": "Palm / wrist",
}
NODE_SHORT = {"thumb": "TH", "ff": "FF", "mf": "MF", "rf": "RF", "lf": "LF", "palm_wrist": "PW"}


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#65717d",
            "axes.labelcolor": "#243446",
            "text.color": "#172938",
            "xtick.color": "#43505d",
            "ytick.color": "#43505d",
            "axes.labelsize": 9,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 11,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig, directory, basename):
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{basename}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def title(fig, title_text, subtitle):
    fig.text(0.065, 0.968, title_text, ha="left", va="top", fontsize=18, fontweight="bold")
    fig.text(0.065, 0.903, subtitle, ha="left", va="top", fontsize=9.5, color="#475968")


def caption(fig, text):
    fig.text(0.065, 0.025, text, fontsize=8, color="#475968", va="bottom", linespacing=1.4)


def grid(ax):
    ax.grid(axis="y", linewidth=0.6, color="#d8dfe5")
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def handles():
    return [
        Line2D([], [], color=c, marker=m, markersize=5, linewidth=1.6, label=n)
        for c, m, n in zip(COLORS, MARKERS, NAMES, strict=True)
    ]


def cell(data, model, regime="shared", mask=False):
    return next(
        c
        for c in data["cells"]
        if (c["model"], c["obs_regime"], c["mask_touch"]) == (model, regime, mask)
    )


def runs(data, model, regime="shared", mask=False):
    return sorted(
        (
            r
            for r in data["runs"]
            if (r["model"], r["obs_regime"], r["mask_touch"]) == (model, regime, mask)
        ),
        key=lambda r: r["seed"],
    )


def hand_figure(rollout, frames):
    fig = plt.figure(figsize=(11.3, 6.7))
    title(
        fig,
        "Six anatomical controllers on the Shadow Hand",
        "BlockRotateZ  ·  Palm-Hub-Star policy  ·  continuous-touch observations",
    )
    gs = fig.add_gridspec(
        2,
        5,
        left=0.065,
        right=0.97,
        top=0.817,
        bottom=0.14,
        height_ratios=[1.45, 1],
        wspace=0.055,
        hspace=0.45,
    )
    tree = fig.add_subplot(gs[0, :3])
    tree.set_title("a   Palm-Hub-Star communication graph")
    tree.axis("off")
    labels = rollout["node_order"]
    coords = {
        "palm_wrist": (0, -0.20),
        "thumb": (-2, 0.64),
        "ff": (-1.10, 1.58),
        "mf": (0, 1.9),
        "rf": (1.10, 1.58),
        "lf": (2, 0.64),
    }
    for i, j in zip(*np.nonzero(np.triu(rollout["adjacency"], 1)), strict=True):
        x, y = zip(coords[labels[i]], coords[labels[j]], strict=True)
        tree.plot(x, y, color="#7aa18e", lw=2.1, solid_capstyle="round")
    for name in labels:
        x, y = coords[name]
        tree.scatter(
            x,
            y,
            s=700,
            color=("#23694f" if name == "palm_wrist" else "#e1efe7"),
            edgecolors="#23694f",
            linewidths=1.1,
            zorder=3,
        )
        tree.text(
            x,
            y,
            NODE_SHORT[name],
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=9,
            color=("white" if name == "palm_wrist" else "#214d39"),
        )
    tree.set(xlim=(-2.5, 2.5), ylim=(-0.61, 2.31))
    table = fig.add_subplot(gs[0, 3:])
    table.axis("off")
    table.set_title("Native anatomical partition")
    positions = (0.015, 0.65, 0.88)
    for x, txt, align in zip(
        positions, ("Node", "Actuators", "Touch"), ("left", "center", "center"), strict=True
    ):
        table.text(
            x, 0.95, txt, fontsize=8, color="#485968", ha=align, va="top", transform=table.transAxes
        )
    for i, node in enumerate(labels):
        y = 0.78 - i * 0.13
        vals = rollout["node_dims"][node]
        for x, txt, align in zip(
            positions,
            (f"{NODE_SHORT[node]}   {NODE_NAMES[node]}", vals["actuators"], vals["touch"]),
            ("left", "center", "center"),
            strict=True,
        ):
            table.text(x, y, str(txt), ha=align, va="center", transform=table.transAxes, fontsize=9)
    for i, (frame, row) in enumerate(zip(frames, rollout["frames"], strict=True)):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(frame, interpolation="lanczos")
        ax.axis("off")
        ax.set_title(
            f"{row['sim_seconds_since_reset']:.0f} s  ·  step {row['step']}", fontsize=9, pad=6
        )
    fig.text(0.065, 0.410, "b   One deterministic MuJoCo rollout", fontsize=11, fontweight="bold")
    final = "success" if rollout["official_final_success"] else "failure"
    floor = "yes" if rollout["final_object_floor_contact"] else "no"
    caption(
        fig,
        "The separate floating block shows the desired orientation. "
        f"Official final-step result: {final}. Final-step object–floor contact: {floor}.\n"
        f"Training seed {rollout['training_seed']}, rollout seed {rollout['rollout_seed']}, 25 Hz.",
    )
    return fig


def pareto_figure(block):
    fig = plt.figure(figsize=(11.3, 5.9))
    title(
        fig,
        "Bandwidth and learning under shared object goals",
        "BlockRotateZ  ·  native touch  ·  three training seeds at the same one-million-step budget",
    )
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [0.9, 1.25]})
    fig.subplots_adjust(left=0.085, right=0.977, top=0.78, bottom=0.25, wspace=0.30)
    left, right = axes
    left.set_title("a   Communication and final success")
    full = cell(block, "full_graph")
    mono = cell(block, "monolithic_mlp")
    left.axhline(100 * mono["success_rate"]["mean"], lw=1.15, ls="--", color=COLORS[0])
    left.text(
        full["communication_scalars"] * 0.54,
        100 * mono["success_rate"]["mean"] + 1.7,
        "Centralized reference",
        fontsize=8,
        color=COLORS[0],
    )
    frontier = sorted(
        (cell(block, m)["communication_scalars"], cell(block, m)["success_rate"]["mean"] * 100)
        for m in block["shared_pareto"]
    )
    left.plot(*zip(*frontier, strict=True), ls=":", color="#67747d", lw=1.25)
    for i, model in enumerate(MODELS):
        item = cell(block, model)
        if model != "monolithic_mlp":
            left.scatter(
                item["communication_scalars"],
                100 * item["success_rate"]["mean"],
                s=57,
                marker=MARKERS[i],
                c=COLORS[i],
                edgecolors="white",
                linewidths=0.7,
                zorder=3,
            )
        reps = runs(block, model)
        steps = np.asarray([r["steps"] for r in reps[0]["curve"]]) / 1e6
        rates = np.asarray([[r["success_rate"] for r in rep["curve"]] for rep in reps]) * 100
        right.plot(
            steps,
            rates.mean(axis=0),
            color=COLORS[i],
            marker=MARKERS[i],
            ms=3,
            markevery=(i, 8),
            lw=1.6,
        )
    left.set(
        xlabel="Explicit FP32 message scalars / control step",
        ylabel="Holdout success (%)",
        xlim=(-35, full["communication_scalars"] + 35),
        ylim=(0, 100),
    )
    left.set_xticks(sorted({c["communication_scalars"] for c in block["cells"]}))
    right.set(
        xlabel="Training interactions (millions)",
        ylabel="Validation success (%)",
        xlim=(0, 1),
        ylim=(0, 100),
    )
    right.set_title("b   Deterministic learning curves")
    for ax in axes:
        grid(ax)
    fig.legend(
        handles=handles(), loc="lower center", bbox_to_anchor=(0.53, 0.113), ncol=6, columnspacing=2
    )
    caption(
        fig,
        "Left: three-seed means of 100 final episodes per seed. The dotted line connects "
        "nondominated graph policies.\nRight: mean validation success at each logged checkpoint, "
        "50 episodes per seed. Markers distinguish policies.",
    )
    return fig


def contact_figure(block, theory):
    fig = plt.figure(figsize=(11.3, 6.05))
    title(
        fig,
        "Goal visibility, tactile access and object motion",
        "BlockRotateZ  ·  frozen-policy evaluation and held-out probes on training replay",
    )
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.08, right=0.975, top=0.78, bottom=0.26, wspace=0.29)
    left.set_title("a   Success under observation changes")
    x = np.arange(len(MODELS))
    conditions = (
        ("shared", False, "S · touch", "#265c80"),
        ("hub_only", False, "H · touch", "#699881"),
        ("shared", True, "S · masked", "#de9967"),
    )
    for k, (regime, mask, name, c) in enumerate(conditions):
        idx = np.arange(1 if regime == "hub_only" else 0, len(MODELS))
        values = [cell(block, MODELS[i], regime, mask)["success_rate"] for i in idx]
        left.bar(
            idx + (k - 1) * 0.25,
            [v["mean"] * 100 for v in values],
            width=0.238,
            color=c,
            label=name,
            yerr=[v["sd"] * 100 for v in values],
            error_kw={"ecolor": "#45515a", "lw": 0.85, "capsize": 2},
        )
    left.set(xticks=x, xticklabels=NAMES, ylim=(0, 105), ylabel="Holdout success (%)")
    left.tick_params(axis="x", labelrotation=25)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.185), ncol=3, columnspacing=1)
    grid(left)
    right.set_title("b   Predictive gain from local touch")
    right.axvline(0, color="#6d7d87", lw=0.9)
    for i, m in enumerate(MODELS):
        reps = runs(theory, m)
        vals = [
            np.mean([n["delta_r2"] for n in rep["contact_probe"]["nodes"].values()]) for rep in reps
        ]
        right.scatter(
            vals,
            i + np.linspace(-0.13, 0.13, len(vals)),
            s=24,
            facecolor="white",
            edgecolor=COLORS[i],
            lw=1.3,
            zorder=2,
        )
        right.scatter(np.mean(vals), i, s=59, color=COLORS[i], marker="D", zorder=3)
    right.set(
        yticks=x,
        yticklabels=NAMES,
        ylim=(len(x) - 0.45, -0.55),
        xlabel=r"Change in held-out $R^2$ from adding touch",
    )
    right.xaxis.set_major_locator(MaxNLocator(5))
    right.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#35485a",
                ls="none",
                label="Seed",
            ),
            Line2D([], [], marker="D", ms=6, color="#35485a", ls="none", label="Mean"),
        ],
        loc="upper right",
        ncol=2,
        bbox_to_anchor=(1.0, -0.12),
    )
    masked_thumb = np.mean(
        [
            n["delta_r2"]
            for rep in runs(theory, "thumb_star", mask=True)
            for n in rep["contact_probe"]["nodes"].values()
        ]
    )
    caption(
        fig,
        "Left: mean ± seed SD. S shares pose and goal. H exposes them only to the palm and applies to graph policies. "
        "\nRight: probes use S/native-policy trajectories. The "
        "target is the next 40 ms rotation vector. Each seed averages six nodes on held-out episodes.\n"
        f"Probes on masked-policy trajectories can generalize poorly. Masked Thumb-Star mean ΔR² was {masked_thumb:.2f}.",
    )
    return fig


def fault_figure(block, fault, theory):
    if not fault["complete"]:
        raise ValueError("Fault report is incomplete")
    fig = plt.figure(figsize=(12.0, 8.15))
    title(
        fig,
        "Response to frozen-policy faults",
        "BlockRotateZ  ·  shared goals and native touch during training  ·  one finger perturbed per episode",
    )
    gs = fig.add_gridspec(
        2,
        6,
        left=0.075,
        right=0.97,
        top=0.835,
        bottom=0.18,
        hspace=0.92,
        wspace=0.50,
        height_ratios=[1.55, 1],
    )
    lock_ax, noise_ax = fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:])
    lock_ax.set_title("a   Actuator output locked at zero")
    noise_ax.set_title("b   Single-finger tactile faults")
    lookup = {(r["model"], r["seed"], r["fault_mode"]): r for r in fault["runs"]}
    fingers = ("thumb", "ff", "mf", "rf", "lf")
    modes = ["none", *(f"lock_finger:{f}" for f in fingers[1:])]
    noise_modes = [
        ["none"],
        *[[f"touch_noise:{f}:{s}" for f in fingers] for s in (0.5, 1.0, 2.0)],
        [f"touch_dropout:{f}" for f in fingers],
    ]

    def retention(model, group):
        vals = []
        for seed in block["seeds"]:
            for mode in group:
                result = lookup[model, seed, mode]
                if result["retention_ratio"] is None:
                    raise ValueError("Retention undefined for zero healthy success rate")
                vals.append(result["retention_ratio"])
        return 100 * np.mean(vals)

    for i, m in enumerate(MODELS):
        params = {"c": COLORS[i], "marker": MARKERS[i], "lw": 1.7, "ms": 4.7, "label": NAMES[i]}
        lock_ax.plot(np.arange(len(modes)), [retention(m, [mode]) for mode in modes], **params)
        series = [retention(m, group) for group in noise_modes]
        noise_ax.plot(range(4), series[:4], **params)
        noise_ax.scatter(4, series[-1], color=COLORS[i], marker=MARKERS[i], s=27)
    lock_ax.set_xticks(range(5), ["Healthy", "Index", "Middle", "Ring", "Little"])
    noise_ax.set_xticks(range(5), ["Healthy", "σ 0.5", "σ 1.0", "σ 2.0", "Dropout"])
    for ax in (lock_ax, noise_ax):
        ax.set_xlim(-0.16, 4.16)
        ax.set_ylabel("Healthy success retained (%)")
        ax.axhline(100, ls=":", lw=1, color="#727b82")
        grid(ax)
    ymax = max(ax.get_ylim()[1] for ax in (lock_ax, noise_ax))
    for ax in (lock_ax, noise_ax):
        ax.set_ylim(0, max(108, ymax + 2))
    fig.legend(
        handles=handles(), loc="center", bbox_to_anchor=(0.52, 0.525), ncol=6, columnspacing=1.9
    )
    fig.text(
        0.075,
        0.405,
        "c   Immediate action sensitivity to each node’s private input",
        fontsize=11,
        fontweight="bold",
    )
    mats = np.stack(
        [
            np.mean([r["jacobian"]["private_mean_frobenius"] for r in runs(theory, m)], axis=0)
            for m in MODELS
        ]
    )
    positive = mats[mats > 0]
    norm = LogNorm(vmin=positive.min(), vmax=positive.max())
    cmap = plt.get_cmap("viridis").with_extremes(bad="#edefee")
    nodes = [NODE_SHORT[n] for n in theory["node_order"]]
    for i, (name, mat) in enumerate(zip(NAMES, mats, strict=True)):
        ax = fig.add_subplot(gs[1, i])
        plotted = ax.imshow(
            np.ma.masked_equal(mat, 0), norm=norm, cmap=cmap, interpolation="nearest"
        )
        ax.set_title(name, fontsize=9, pad=5)
        ax.set(
            xticks=range(6), xticklabels=nodes, yticks=range(6), yticklabels=nodes if i == 0 else []
        )
        if i == 0:
            ax.set_ylabel("Action node", fontsize=8, labelpad=1)
        ax.tick_params(labelsize=7, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    scale = fig.add_axes([0.685, 0.121, 0.25, 0.014])
    bar = fig.colorbar(plotted, cax=scale, orientation="horizontal")
    ticks = np.geomspace(norm.vmin, norm.vmax, 4)
    bar.set_ticks(ticks, labels=[f"{value:.2f}" for value in ticks])
    bar.ax.minorticks_off()
    bar.set_label(r"Mean private Jacobian block norm $\|J_{i,k}\|_F$", fontsize=8)
    bar.ax.tick_params(labelsize=7, length=2)
    fig.text(
        0.078,
        0.132,
        "Columns: input node    ·    Rows: action node    ·    Light gray: exact zero\n"
        "TH, FF, MF, RF, LF, PW: thumb, index, middle, ring, little, palm/wrist.",
        fontsize=8,
    )
    caption(
        fig,
        "Retention is fault / healthy success on paired episodes (100 per seed and fault); "
        "tactile curves average five fingers before averaging seeds.\n"
        "Heatmaps share a logarithmic scale. Each cell averages sensitivity measurements from "
        "the final training rollout across three checkpoints.",
    )
    return fig


def geometry_figure(block, egg):
    fig = plt.figure(figsize=(9.8, 5.9))
    title(
        fig,
        "Topology rankings across two object geometries",
        "Regime S  ·  native touch  ·  separately trained policies at matched budgets",
    )
    ax = fig.subplots()
    fig.subplots_adjust(left=0.093, right=0.975, bottom=0.25, top=0.785)
    for i, m in enumerate(MODELS):
        data = [cell(report, m)["success_rate"] for report in (block, egg)]
        for j, (value, marker, color) in enumerate(
            zip(data, ("o", "s"), ("#286788", "#d36e3f"), strict=True)
        ):
            shift = (j - 0.5) * 0.28
            vals = 100 * np.array(value["values"])
            ax.scatter(
                i + shift + np.linspace(-0.045, 0.045, len(vals)),
                vals,
                c=color,
                alpha=0.35,
                s=17,
                edgecolor="none",
                zorder=2,
            )
            ax.errorbar(
                i + shift,
                100 * value["mean"],
                yerr=100 * value["sd"],
                fmt=marker,
                color=color,
                ms=7,
                capsize=3.2,
                lw=1.4,
                zorder=3,
                mec="white",
                mew=0.6,
            )
    ax.set(
        xticks=range(len(MODELS)),
        xticklabels=NAMES,
        ylabel="Holdout success (%)",
        ylim=(0, 105),
        xlim=(-0.55, len(MODELS) - 0.45),
    )
    ax.set_title("Official rotation task success")
    grid(ax)
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", color="#286788", label="BlockRotateZ"),
            Line2D([], [], ls="", marker="s", color="#d36e3f", label="EggRotate"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, -0.1),
        ncol=2,
    )
    caption(
        fig,
        "Large markers show means, bars show sample SD and small markers show individual "
        "training seeds. Each seed uses 100 holdout episodes.\n"
        "BlockRotateZ and EggRotate each supply their native goals and success criteria.",
    )
    return fig
