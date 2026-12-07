"""Render final T3 tables and publication figures exclusively from measured run logs."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import spearmanr

LOGS = Path("results/logs")
FIGURES = Path("results/figures")
SUMMARY = Path("results/summary_final.md")
TASKS = ("BlockRotateZ", "EggRotate")
SEEDS = (42, 43, 44)
BASE_MODELS = (
    "monolithic_mlp",
    "full_graph",
    "palm_star",
    "thumb_star",
    "adjacent_chain",
    "no_comm",
)
POLICIES = (*BASE_MODELS, "full_graph+kl", "thumb_star+kl", "palm_star+kl")
FAULT_CLASSES = (
    "none",
    "lock_finger",
    "touch_noise:0.5",
    "touch_noise:1.0",
    "touch_noise:2.0",
    "touch_noise:4.0",
    "touch_dropout",
)
FAULT_NAMES = {
    "none": "Healthy",
    "lock_finger": "Lock",
    "touch_noise:0.5": "Noise σ=0.5",
    "touch_noise:1.0": "Noise σ=1",
    "touch_noise:2.0": "Noise σ=2",
    "touch_noise:4.0": "Noise σ=4",
    "touch_dropout": "Dropout",
}
NAMES = {
    "monolithic_mlp": "Monolithic-MLP",
    "full_graph": "Full-Graph-GNN",
    "palm_star": "Palm-Star",
    "thumb_star": "Thumb-Star",
    "adjacent_chain": "Adjacent-Chain",
    "no_comm": "No-Comm",
    "full_graph+kl": "Full-Graph + KL",
    "thumb_star+kl": "Thumb-Star + KL",
    "palm_star+kl": "MST / Palm-Star + KL",
}
COLORS = {
    "monolithic_mlp": "#303A46",
    "full_graph": "#5C89AA",
    "palm_star": "#329379",
    "thumb_star": "#D98B32",
    "adjacent_chain": "#9273AD",
    "no_comm": "#B45F66",
    "full_graph+kl": "#4055A8",
    "thumb_star+kl": "#C37B25",
    "palm_star+kl": "#00856A",
}
SHOWDOWN = ("monolithic_mlp", "full_graph", "full_graph+kl", "thumb_star+kl", "palm_star+kl")
MARKERS = {
    "monolithic_mlp": "D",
    "full_graph": "o",
    "full_graph+kl": "s",
    "thumb_star+kl": "^",
    "palm_star+kl": "P",
}


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def seed_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Every final estimate requires exactly three finite training-seed values")
    return {
        "values": values.tolist(),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
    }


def fmt(values, scale=100, decimals=2):
    summary = seed_stats(values)
    return f"{summary['mean'] * scale:.{decimals}f} ± {summary['sd'] * scale:.{decimals}f}"


def latex_escape(value):
    text = str(value)
    replacements = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}
    text = "".join(replacements.get(character, character) for character in text)
    return text.replace("±", r"$\pm$").replace("σ", r"$\sigma$").replace("Δ", r"$\Delta$")


def table(title, headers, rows):
    """Use the identical measured grid for Markdown and copyable standalone LaTeX."""
    rows = [[str(value) for value in row] for row in rows]
    if any(len(row) != len(headers) for row in rows):
        raise ValueError(f"Ragged report table: {title}")

    def markdown(row):
        return "| " + " | ".join(row) + " |"

    text = [markdown(headers), markdown(["---"] + ["---:"] * (len(headers) - 1))]
    text.extend(markdown(row) for row in rows)
    text += [
        "",
        "<details><summary>Copy LaTeX table</summary>",
        "",
        "```latex",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + latex_escape(title) + "}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\hline",
        " & ".join(map(latex_escape, headers)) + r" \\",
        r"\hline",
    ]
    text.extend(" & ".join(map(latex_escape, row)) + r" \\" for row in rows)
    text += [r"\hline", r"\end{tabular}}", r"\end{table*}", "```", "", "</details>"]
    return "\n".join(text)


def grouped_runs(document):
    if not document.get("complete"):
        raise ValueError("Final reporting requires a complete evaluation document")
    groups = {}
    for row in document["runs"]:
        meta = row["metadata"]
        key = meta["task"], meta["policy_id"]
        groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        rows.sort(key=lambda row: row["metadata"]["seed"])
        if tuple(row["metadata"]["seed"] for row in rows) != SEEDS:
            raise ValueError(f"Missing or duplicate training seed in {key}")
    return groups


def healthy_values(groups, task, policy):
    rows = groups[task, policy]
    if any(
        (row["healthy_b5"]["first_seed"], row["healthy_b5"]["episodes"]) != (420000000, 100)
        for row in rows
    ):
        raise ValueError("Healthy comparison must retain the archived B5 episode schedule")
    return [row["healthy_b5"]["success_rate"] for row in rows]


def fault_values(groups, policy, kind, metric="success_rate"):
    rows = groups["BlockRotateZ", policy]
    return [row["fault_aggregate"][kind][metric] for row in rows]


def paired_values(first, second):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    seed_stats(a)
    seed_stats(b)
    return (a - b).tolist()


def figure6_data(theory, b5):
    """T1 cut scores stay fixed; verify the corresponding archived B5 observations."""
    if not b5.get("complete"):
        raise ValueError("Archived B5 evaluation is incomplete")
    panels = []
    for task in TASKS:
        calibration = theory["tasks"][task]
        points = []
        for cut in calibration["phase1_topologies"]:
            rows = sorted(
                (
                    row
                    for row in b5["runs"]
                    if row["task"] == task
                    and row["model"] == cut["topology"]
                    and row["obs_regime"] == "shared"
                    and not row["mask_touch"]
                ),
                key=lambda row: row["seed"],
            )
            if tuple(row["seed"] for row in rows) != SEEDS:
                raise ValueError("T1 alignment requires three complete Phase 1 baselines")
            values = [row["success_rate"] for row in rows]
            np.testing.assert_array_equal(values, cut["b5_success_per_seed"])
            points.append(
                {
                    "model": cut["topology"],
                    "cut_energy": cut["l2"],
                    "cut_l1": cut["l1"],
                    "success": seed_stats(values),
                }
            )
        rho = float(
            spearmanr(
                [row["cut_energy"] for row in points], [row["success"]["mean"] for row in points]
            ).statistic
        )
        if not np.isclose(rho, calibration["spearman"]["l2"]["rho_cut_vs_success"]):
            raise ValueError("Archived theory alignment changed")
        panels.append(
            {"task": task, "rho": rho, "points": points, "mst": calibration["jacobian_mst"]}
        )
    return panels


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#637281",
            "axes.labelcolor": "#273747",
            "text.color": "#233445",
            "xtick.color": "#435464",
            "ytick.color": "#435464",
            "legend.fontsize": 9,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def axis_style(ax):
    ax.grid(axis="y", color="#DEE4EA", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def poppler_tool(name):
    # The bundled Poppler can require a newer glibc than this workstation.
    candidates = [str(Path("/usr/bin") / name), shutil.which(name)]
    for candidate in dict.fromkeys(path for path in candidates if path):
        if Path(candidate).is_file():
            check = subprocess.run([candidate, "-v"], capture_output=True, text=True, check=False)
            if check.returncode == 0:
                return candidate
    raise RuntimeError(f"No working {name}; PDF visual inspection cannot proceed")


def save_figure(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = {kind: FIGURES / f"{stem}.{kind}" for kind in ("png", "pdf")}
    for path in paths.values():
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    information = subprocess.check_output([poppler_tool("pdfinfo"), str(paths["pdf"])], text=True)
    pages = re.search(r"^Pages:\s+(\d+)\s*$", information, re.MULTILINE)
    if pages is None or int(pages.group(1)) != 1:
        raise ValueError("Each publication figure must be exactly one PDF page")
    with Image.open(paths["png"]) as picture:
        size, dpi = list(picture.size), list(picture.info.get("dpi", ()))
    if len(dpi) != 2 or not all(abs(value - 300) < 0.1 for value in dpi):
        raise ValueError("Figure PNG must encode 300 DPI")
    preview = Path("tmp/pdfs") / ("t3_" + stem)
    preview.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            poppler_tool("pdftoppm"),
            "-singlefile",
            "-r",
            "130",
            "-png",
            str(paths["pdf"]),
            str(preview),
        ],
        check=True,
    )
    return {
        "outputs": {
            key: {"path": str(path), "sha256": digest(path)} for key, path in paths.items()
        },
        "pdf_pages": 1,
        "png_size_pixels": size,
        "png_dpi": dpi,
        "inspection_preview": str(preview.with_suffix(".png")),
    }


def render_figure6(panels):
    style()
    fig = plt.figure(figsize=(11.8, 5.8))
    fig.text(
        0.07,
        0.955,
        "Theory calibration on two manipulation tasks",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.07,
        0.897,
        "Frozen Phase 1 policies | B5 success | mean ± sample SD over 3 training seeds",
        fontsize=10,
        color="#596979",
        va="top",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.79, bottom=0.20, wspace=0.24)
    offsets = {
        "BlockRotateZ": {
            "full_graph": (13, 10),
            "palm_star": (-10, -31),
            "thumb_star": (17, 18),
            "adjacent_chain": (-30, -42),
            "no_comm": (-38, 18),
        },
        "EggRotate": {
            "full_graph": (13, -2),
            "palm_star": (-20, 19),
            "thumb_star": (17, 18),
            "adjacent_chain": (-12, -27),
            "no_comm": (-42, 14),
        },
    }
    for letter, panel, ax in zip("ab", panels, axes, strict=True):
        task = panel["task"]
        ax.set_title(f"{letter}  {task}", pad=14)
        for point in panel["points"]:
            model = point["model"]
            mean, sd = point["success"]["mean"] * 100, point["success"]["sd"] * 100
            color = COLORS[model]
            ax.errorbar(
                point["cut_energy"],
                mean,
                yerr=sd,
                fmt="*" if model == "palm_star" else "o",
                color=color,
                markersize=13 if model == "palm_star" else 7,
                capsize=4,
                linewidth=1.5,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=4,
            )
            label = "Palm-Star (MST)" if model == "palm_star" else NAMES[model]
            ax.annotate(
                label,
                (point["cut_energy"], mean),
                xytext=offsets[task][model],
                textcoords="offset points",
                fontsize=8.8,
                ha="right" if offsets[task][model][0] < 0 else "left",
                va="center",
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.65, "shrinkB": 7},
            )
        max_cut = max(point["cut_energy"] for point in panel["points"])
        ax.set_xlim(-0.6, max_cut + 0.9)
        ax.set_ylim(30, 101)
        ax.set_xlabel(r"Missing-edge cut energy $L_{\mathrm{cut}}(G)$")
        ax.set_ylabel("B5 healthy success (%)")
        ax.text(
            0.97,
            0.96,
            rf"Spearman $\rho={panel['rho']:.2f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none"},
        )
        axis_style(ax)
    fig.text(
        0.07,
        0.09,
        "MST selection uses healthy teacher Jacobians only; both derived trees equal Palm-Star.",
        fontsize=9,
        color="#596979",
    )
    fig.text(
        0.07,
        0.05,
        "Five dependent topology points: correlation is descriptive, not a guarantee of return or training success.",
        fontsize=8.7,
        color="#596979",
    )
    return save_figure(fig, "fig6_theory_cut_alignment")


def figure7_data(matrix_groups, fault_groups):
    curves = []
    for policy in SHOWDOWN:
        rows = matrix_groups["BlockRotateZ", policy]
        counts = [row["compute"]["communication_scalars"] for row in rows]
        if len(set(counts)) != 1:
            raise ValueError("Communication cost changed across training seeds")
        curves.append(
            {
                "policy_id": policy,
                "scalars_per_step": counts[0],
                "b5_healthy": seed_stats(healthy_values(matrix_groups, "BlockRotateZ", policy)),
                "faults": {
                    kind: seed_stats(fault_values(fault_groups, policy, kind))
                    for kind in FAULT_CLASSES
                },
                "compute": rows[0]["compute"],
            }
        )
    mst = next(row for row in curves if row["policy_id"] == "palm_star+kl")
    full = next(row for row in curves if row["policy_id"] == "full_graph+kl")
    mono = next(row for row in curves if row["policy_id"] == "monolithic_mlp")
    return {
        "curves": curves,
        "mst_to_full_graph_bandwidth_ratio": mst["scalars_per_step"] / full["scalars_per_step"],
        "mono_to_mst_max_node_parameter_ratio": (
            mono["compute"]["max_node_parameters"] / mst["compute"]["max_node_parameters"]
        ),
        "max_node_parameters": {
            "mst": mst["compute"]["max_node_parameters"],
            "monolithic": mono["compute"]["max_node_parameters"],
        },
        "interpretation": "Two distinct references: message ratio versus Full-Graph+KL; "
        "maximum-node parameter ratio versus Monolithic. Not a total-network ratio.",
    }


def render_figure7(data):
    style()
    fig = plt.figure(figsize=(12.6, 6.5))
    fig.text(
        0.065,
        0.958,
        "A fair distilled comparison across health and faults",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.065,
        0.905,
        "BlockRotateZ | mean ± sample SD over 3 training seeds | native 25 Hz physics",
        fontsize=10,
        color="#596979",
        va="top",
    )
    grid = fig.add_gridspec(
        1, 2, left=0.065, right=0.97, top=0.745, bottom=0.22, width_ratios=(1.33, 1), wspace=0.23
    )
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    left.set_title("a  Paired B4 absolute success", pad=13)
    right.set_title("b  Success versus explicit messages", pad=13)
    x = np.arange(len(FAULT_CLASSES))
    for curve in data["curves"]:
        policy, color = curve["policy_id"], COLORS[curve["policy_id"]]
        values = [curve["faults"][kind]["mean"] * 100 for kind in FAULT_CLASSES]
        sd = [curve["faults"][kind]["sd"] * 100 for kind in FAULT_CLASSES]
        highlight = policy == "palm_star+kl"
        left.errorbar(
            x,
            values,
            yerr=sd,
            color=color,
            marker=MARKERS[policy],
            linewidth=2.3 if highlight else 1.5,
            markersize=6 if highlight else 5,
            capsize=3,
            elinewidth=0.8,
            alpha=1 if highlight else 0.90,
            zorder=5 if highlight else 3,
        )
        bandwidth = curve["scalars_per_step"]
        healthy, noise = curve["b5_healthy"], curve["faults"]["touch_noise:4.0"]
        right.plot(
            [bandwidth, bandwidth],
            [healthy["mean"] * 100, noise["mean"] * 100],
            color=color,
            linewidth=0.7,
            alpha=0.55,
        )
        right.errorbar(
            bandwidth,
            healthy["mean"] * 100,
            yerr=healthy["sd"] * 100,
            fmt="o",
            color=color,
            markersize=4.7,
            capsize=3,
            linewidth=1.0,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=4,
        )
        right.errorbar(
            bandwidth,
            noise["mean"] * 100,
            yerr=noise["sd"] * 100,
            fmt="D",
            color=color,
            markersize=8.0,
            capsize=3,
            linewidth=1.0,
            markerfacecolor="none",
            markeredgewidth=1.5,
            zorder=5,
        )
    left.set_xticks(
        x, ["Healthy", "Lock", "Noise\n0.5", "Noise\n1", "Noise\n2", "Noise\n4", "Dropout"]
    )
    left.set_ylabel("Absolute success (%)")
    left.set_xlim(-0.25, 6.25)
    right.set_xticks([0, 160, 480])
    right.set_xlim(-35, 515)
    right.set_xlabel("FP32 message scalars per control step")
    right.set_ylabel("Absolute success (%)")
    all_values = [
        point["mean"] * 100 - point["sd"] * 100
        for row in data["curves"]
        for point in (row["b5_healthy"], *row["faults"].values())
    ]
    bottom = max(0, min(40, np.floor(min(all_values) / 10) * 10 - 5))
    for ax in (left, right):
        ax.set_ylim(bottom, 102)
        axis_style(ax)
    method_handles = [
        Line2D(
            [],
            [],
            color=COLORS[policy],
            marker=MARKERS[policy],
            linewidth=1.7,
            markersize=5,
            label=NAMES[policy],
        )
        for policy in SHOWDOWN
    ]
    fig.legend(
        handles=method_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.855),
        ncol=5,
        columnspacing=1.5,
        handlelength=1.9,
        fontsize=8.8,
    )
    right.legend(
        handles=[
            Line2D([], [], color="#526272", marker="o", linestyle="none", label="B5 healthy"),
            Line2D(
                [],
                [],
                color="#526272",
                marker="D",
                markerfacecolor="none",
                linestyle="none",
                label=r"B4 noise $\sigma=4$",
            ),
        ],
        loc="lower right",
        fontsize=8.3,
        handletextpad=0.6,
    )
    mst_cost = next(
        row["scalars_per_step"] for row in data["curves"] if row["policy_id"] == "palm_star+kl"
    )
    full_cost = next(
        row["scalars_per_step"] for row in data["curves"] if row["policy_id"] == "full_graph+kl"
    )
    nodes = data["max_node_parameters"]
    fig.text(
        0.065,
        0.11,
        f"MST+KL: {mst_cost}/{full_cost} message scalars versus Full-Graph+KL; "
        f"{nodes['mst']:,}/{nodes['monolithic']:,} maximum-node parameters versus Monolithic.",
        fontsize=9,
        color="#596979",
    )
    fig.text(
        0.065,
        0.067,
        "All KL students reuse a same-seed 1M-step teacher + 1M student steps. "
        "B4 and B5 use separate paired episode schedules.",
        fontsize=8.8,
        color="#596979",
    )
    fig.text(
        0.065,
        0.03,
        "Zero explicit messages for Monolithic excludes its centralized sensing bus; "
        "the curve summarizes measured trade-offs, not universal superiority.",
        fontsize=8.5,
        color="#596979",
    )
    return save_figure(fig, "fig7_closed_loop_showdown")


def available_policies(groups, task):
    return [policy for policy in POLICIES if (task, policy) in groups]


def compare_pairs(task):
    pairs = [
        ("palm_star+kl", "palm_star"),
        ("thumb_star+kl", "thumb_star"),
        ("palm_star+kl", "thumb_star+kl"),
        ("palm_star+kl", "monolithic_mlp"),
        ("palm_star+kl", "full_graph"),
        ("thumb_star+kl", "monolithic_mlp"),
    ]
    if task == "BlockRotateZ":
        pairs += [
            ("full_graph+kl", "full_graph"),
            ("palm_star+kl", "full_graph+kl"),
            ("thumb_star+kl", "full_graph+kl"),
        ]
    return pairs


def inherited_design_steps(training):
    """Count each task's reused design teachers once, not once per MST student."""
    by_task = {}
    for row in training["runs"]:
        value = row["inherited_topology_design_steps"]
        if value:
            previous = by_task.setdefault(row["task"], value)
            if previous != value:
                raise ValueError("Inconsistent inherited topology-design budget within task")
    total = sum(by_task.values())
    if total != training["planned_budget"]["inherited_topology_design_teacher_steps"]:
        raise ValueError("Inherited topology-design manifest does not reconcile")
    return total


def cohort_training_ledger(matrix, training):
    actors = [row["metadata"] for row in matrix["runs"]]
    by_hash = {row["checkpoint_sha256"]: row for row in actors}
    baseline = [row for row in actors if not row["distillation"]]
    students = [row for row in actors if row["distillation"]]
    if len(actors) != len(by_hash) or len(baseline) != 36 or len(students) != 15:
        raise ValueError("Full cohort ledger requires 36 distinct baselines and 15 students")
    if any(row["actor_training_steps"] != 1_000_000 for row in actors):
        raise ValueError("Every cohort actor must retain its verified 1M training budget")
    baseline_hashes = {row["checkpoint_sha256"] for row in baseline}
    student_hashes = {row["checkpoint_sha256"] for row in students}
    if student_hashes != {row["checkpoint_sha256"] for row in training["runs"]}:
        raise ValueError("Cohort students differ from completed training manifest")
    teacher_hashes = {row["teacher_sha256"] for row in training["runs"]}
    if not teacher_hashes.issubset(baseline_hashes):
        raise ValueError("Inherited teachers must be a subset of the Phase 1 comparison baselines")
    return {
        "historical_phase1_baseline_training_steps": sum(
            row["actor_training_steps"] for row in baseline
        ),
        "distinct_cohort_actor_training_steps": sum(row["actor_training_steps"] for row in actors),
        "cohort_actors": len(actors),
        "cohort_baselines": len(baseline),
        "cohort_students": len(students),
        "teacher_history_is_subset_of_baseline_history": True,
    }


def compute_ledger(training, matrix, faults):
    if not training.get("complete"):
        raise ValueError("Final budget accounting requires all authorized training cells")
    rows = training["runs"]
    if len(rows) != 15 or sum(bool(row["reused_training"]) for row in rows) != 2:
        raise ValueError("Expected thirteen new students and two reused T2 students")
    new = [row for row in rows if not row["reused_training"]]
    reused = [row for row in rows if row["reused_training"]]
    # Matrix entries own B5, fault entries own B4. Use outcome source, never sum
    # the same full receipt twice across these two top-level documents.
    eval_new, eval_reused = 0, 0
    for row in matrix["runs"]:
        result = row["healthy_b5"]
        target = "new" if result.get("source") == "new_t3_frozen_evaluation" else "reused"
        if target == "new":
            eval_new += result["episodes"] * 100
        else:
            eval_reused += result["episodes"] * 100
    for row in faults["runs"]:
        for result in row["fault_conditions"].values():
            if result.get("source") == "new_t3_frozen_evaluation":
                eval_new += result["episodes"] * 100
            else:
                eval_reused += result["episodes"] * 100
    teacher_by_hash = {}
    for row in rows:
        teacher_by_hash[row["teacher_sha256"]] = row["teacher_training_steps"]
    ledger = {
        "new_student_training_steps": sum(row["steps"] for row in new),
        "new_student_internal_eval_steps": sum(row["eval_steps"] for row in new),
        "new_gradient_updates": sum(row["updates"] for row in new),
        "reused_t2_student_training_steps": sum(row["steps"] for row in reused),
        "reused_t2_internal_eval_steps": sum(row["eval_steps"] for row in reused),
        "new_frozen_evaluation_steps": eval_new,
        "reused_frozen_evaluation_steps": eval_reused,
        "unique_reused_teacher_training_steps": sum(teacher_by_hash.values()),
        "inherited_topology_design_teacher_steps": inherited_design_steps(training),
        "logical_teacher_references_across_students": sum(
            row["teacher_training_steps"] for row in rows
        ),
        "total_student_training_steps_in_cohort": sum(row["steps"] for row in rows),
        "new_training_elapsed_s_sum": sum(row["elapsed_s"] for row in new),
        "new_training_runs": len(new),
        "reused_training_runs": len(reused),
    }
    ledger.update(cohort_training_ledger(matrix, training))
    training_keys = {
        "new_t3_student_steps": "new_student_training_steps",
        "reused_t2_student_steps": "reused_t2_student_training_steps",
        "new_t3_internal_eval_steps": "new_student_internal_eval_steps",
        "reused_t2_internal_eval_steps": "reused_t2_internal_eval_steps",
        "unique_existing_teacher_steps": "unique_reused_teacher_training_steps",
    }
    for source, target in training_keys.items():
        if matrix["training_budget"][source] != ledger[target]:
            raise ValueError(f"Training ledger disagrees with evaluation manifest: {source}")
    for source, target in (
        ("new_all_frozen_steps", "new_frozen_evaluation_steps"),
        ("reused_all_frozen_steps", "reused_frozen_evaluation_steps"),
    ):
        if matrix["evaluation_budget"][source] != ledger[target]:
            raise ValueError(f"Frozen-evaluation ledger double count or mismatch: {source}")
    return ledger


def runtime_notes(runtime, legacy_runtime, preflight):
    current_version = re.search(r"Kernel Module.*?\s(\d+\.\d+\.\d+)", runtime["kernel"])
    historical_version = re.search(
        r"Kernel Module.*?\s(\d+\.\d+\.\d+)", legacy_runtime["kernel_module_version_text"]
    )
    if current_version is None or historical_version is None or not runtime["no_driver_override"]:
        raise ValueError("Runtime disclosure requires the recorded current and archived drivers")
    if preflight["new_environment_steps"] != 0 or preflight["reused_for_student_training"]:
        raise ValueError("Preflight ledger assumes zero new steps and discarded benchmark learners")
    benchmark_updates = len(preflight["measurements"]) * (
        preflight["warmup_updates"] + preflight["timed_updates"]
    )
    return [
        "## Runtime provenance and compatibility scope",
        "",
        (
            f"T3 ran on {runtime['device']} with NVIDIA kernel/userspace "
            f"{current_version.group(1)}, PyTorch {runtime['torch']} and CUDA {runtime['cuda']}. "
            "The kernel and installed user libraries match; T3 uses no process-scoped "
            "driver-library override. See [T3 runtime record](logs/t3_runtime_environment.json). "
            f"The historical T2 seed-42 runs used NVIDIA {historical_version.group(1)} with "
            "the process-only library override documented in the archived "
            "[T1/T2 runtime record](logs/t1_runtime_environment.json). The two accepted "
            "T2 students (Palm/MST + KL and Thumb-Star + KL) are retained unchanged as "
            "requested, alongside thirteen new T3 students. Training source code and "
            "protocol are frozen, but the GPU driver versions across these stages are "
            "not identical. No equivalence of their GPU training trajectories is assumed."
        ),
        "",
        (
            "The 72-checkpoint Phase 1 CPU FP32 action-fingerprint check addresses "
            "backward-compatible loading and outputs under its fixed inference settings. "
            "It is separate from GPU training determinism and cannot establish that "
            "different driver versions produce identical learned policies. All reported "
            "T3 latency comparisons are measured afresh on the same current host and device."
        ),
        "",
        (
            f"The [CPU/GPU preflight](logs/t3_preflight.json) used {benchmark_updates} "
            "warmup/timed gradient batches across disposable learners and an archived "
            "healthy HER batch. It generated zero new environment interactions and its "
            "learners were discarded; its updates are not included among student-training "
            "updates. The interaction ledger therefore adds no preflight samples."
        ),
        "",
    ]


def report_text(matrix, faults, training, theory, t2, runtime, legacy_runtime, preflight):
    healthy, fault = grouped_runs(matrix), grouped_runs(faults)
    ledger = compute_ledger(training, matrix, faults)
    block_mst = healthy_values(healthy, "BlockRotateZ", "palm_star+kl")
    block_full = healthy_values(healthy, "BlockRotateZ", "full_graph+kl")
    egg_mst = healthy_values(healthy, "EggRotate", "palm_star+kl")
    egg_thumb = healthy_values(healthy, "EggRotate", "thumb_star+kl")
    egg_delta = paired_values(egg_mst, egg_thumb)
    text = [
        "# DexCollab - final Route B theory-guided results",
        "",
        (
            f"The fair Block comparison shows a bandwidth/fault-tolerance trade-off: "
            f"MST/Palm-Star + KL reaches {fmt(block_mst)}% B5 healthy success versus "
            f"{fmt(block_full)}% for Full-Graph + KL. At B4 noise σ=4 their absolute "
            f"success rates are {fmt(fault_values(fault, 'palm_star+kl', 'touch_noise:4.0'))}% "
            f"and {fmt(fault_values(fault, 'full_graph+kl', 'touch_noise:4.0'))}%, respectively, "
            "with 160 versus 480 message scalars per step. Full tables below retain "
            "the health/Lock counterexamples and paired variability."
        ),
        "",
        (
            f"On Egg, MST/Palm-Star + KL reaches {fmt(egg_mst)}% while Thumb-Star + KL "
            f"reaches {fmt(egg_thumb)}%; the matched-seed difference is {fmt(egg_delta)} pp. "
            + (
                "The hypothesized stable cross-geometry superiority of the lower-cut MST "
                "is not supported. KL improves both original star policies, but the frozen "
                "teacher cut does not guarantee the ranking of policies learned after distillation."
                if np.mean(egg_delta) <= 0 or not all(value > 0 for value in egg_delta)
                else "All measured Egg seed differences favor the lower-cut MST; "
                "this three-seed observation remains an empirical result rather than a return guarantee."
            )
        ),
        "",
        (
            "All policies use the official 24-DoF Shadow Hand at 25 Hz, shared object/goal "
            "observations and native touch. Three training seeds (42, 43, 44) are the units of "
            "replication. Every uncertainty below is the sample standard deviation (ddof=1), "
            "not a confidence interval and not episode-level variability."
        ),
        "",
        (
            "T3 adds the same-teacher, same-budget Full-Graph + KL control on BlockRotateZ. "
            "Every KL student uses coefficient 0.1, linear annealing to zero at 500k student "
            "steps, and a full 1M student steps. The teacher is the matching task and training "
            "seed's completed Phase 1 Monolithic-MLP. No fault labels, artificial delays or "
            "control-rate changes enter training. Spectral normalization remains a separate "
            "T2 seed-42 ablation and is not expanded in T3."
        ),
        "",
        (
            "B5 healthy reset seeds are 420000000-420000099. B4 healthy and each fault use "
            "240000000-240000099. Success is the final-step official is_success at step 100. "
            "Locks average four non-thumb digits; noise/dropout average five digits. Retention "
            "is computed within each training seed against its own paired B4 healthy score, "
            "then averaged over training seeds."
        ),
        "",
    ]
    text += runtime_notes(runtime, legacy_runtime, preflight)
    text += ["## Frozen T1 theory calibration", ""]
    theory_rows = []
    for task in TASKS:
        calibrated = theory["tasks"][task]
        for topology in calibrated["phase1_topologies"]:
            theory_rows.append(
                [
                    task,
                    NAMES[topology["topology"]],
                    f"{topology['l2']:.6f}",
                    f"{topology['l1']:.6f}",
                    fmt(topology["b5_success_per_seed"]),
                ]
            )
        rho = calibrated["spearman"]["l2"]["rho_cut_vs_success"]
        text += [
            (
                f"{task}: descriptive Spearman correlation across the five graph topologies "
                f"is {rho:.2f}. The teacher-only maximum spanning tree is Palm-Star: "
                "Thumb–Palm, FF–Palm, MF–Palm, RF–Palm and LF–Palm. These five undirected "
                "edges cost 160 FP32 scalars per step under one message-passing round."
            ),
            "",
        ]
    text += [
        table(
            "Frozen T1 RMS missing-edge cut energy and paired Phase 1 B5 success",
            ["Task", "Topology", "Squared cut energy", "L1 cut", "B5 success ± SD (%)"],
            theory_rows,
        ),
        "",
        (
            "The primary cut is the sum of squared missing directed entries of the "
            "strictly paired RMS coupling matrix. It is not the square root of that sum. "
            "The Block Palm/Thumb rank inversion in the undistilled baselines is retained "
            "honestly: the primary correlation is not a perfect ordering in both tasks."
        ),
        "",
        "## Three-seed healthy performance",
        "",
    ]
    health_rows = []
    for task in TASKS:
        for policy in available_policies(healthy, task):
            values = healthy_values(healthy, task, policy)
            health_rows.append(
                [
                    task,
                    NAMES[policy],
                    fmt(values),
                    " / ".join(f"{100 * value:.0f}" for value in values),
                ]
            )
    text += [
        table(
            "B5 healthy success across three training seeds",
            ["Task", "Policy", "Mean ± SD (%)", "Seeds 42 / 43 / 44 (%)"],
            health_rows,
        ),
        "",
        "## Matched-seed healthy differences",
        "",
        (
            "Differences are formed within each training seed before computing mean ± SD. "
            "Positive values favor the first policy. No equivalence margin or significance "
            "claim is inferred from only three training seeds."
        ),
        "",
    ]
    healthy_contrasts = []
    for task in TASKS:
        for policy, reference in compare_pairs(task):
            values = paired_values(
                healthy_values(healthy, task, policy), healthy_values(healthy, task, reference)
            )
            healthy_contrasts.append(
                [
                    task,
                    NAMES[policy],
                    NAMES[reference],
                    fmt(values),
                    " / ".join(f"{100 * value:+.0f}" for value in values),
                ]
            )
    text += [
        table(
            "B5 paired success differences",
            ["Task", "Policy", "Reference", "Paired Δ ± SD (pp)", "Seeds 42 / 43 / 44 (pp)"],
            healthy_contrasts,
        ),
        "",
        "## BlockRotateZ zero-shot faults",
        "",
        (
            "Each mode contains 100 paired episodes per checkpoint. A retention above "
            "100% is possible on finite episodes. Both absolute success and retention "
            "are reported; these are different outcomes."
        ),
        "",
    ]
    fault_headers = [
        "Policy",
        "Healthy B4",
        "Lock",
        "Noise 0.5",
        "Noise 1",
        "Noise 2",
        "Noise 4",
        "Dropout",
    ]
    for metric, title in (
        ("success_rate", "Absolute success (%)"),
        ("retention_ratio", "Healthy retention (%)"),
    ):
        rows = [
            [
                NAMES[policy],
                *[fmt(fault_values(fault, policy, kind, metric)) for kind in FAULT_CLASSES],
            ]
            for policy in available_policies(fault, "BlockRotateZ")
        ]
        text += [
            "### " + title,
            "",
            table("B4 " + title + " across three training seeds", fault_headers, rows),
            "",
        ]
    per_seed_faults = []
    for policy in available_policies(fault, "BlockRotateZ"):
        for row in fault["BlockRotateZ", policy]:
            per_seed_faults.append(
                [
                    NAMES[policy],
                    row["metadata"]["seed"],
                    *[
                        f"{100 * row['fault_aggregate'][kind]['success_rate']:.2f}"
                        for kind in FAULT_CLASSES
                    ],
                ]
            )
    text += [
        "### Per-seed absolute fault success",
        "",
        table(
            "B4 per-training-seed success percentages",
            ["Policy", "Training seed", *fault_headers[1:]],
            per_seed_faults,
        ),
        "",
        "### Paired fault differences",
        "",
    ]
    rows = []
    for policy, reference in (
        ("palm_star+kl", "monolithic_mlp"),
        ("palm_star+kl", "full_graph+kl"),
        ("palm_star+kl", "thumb_star+kl"),
        ("palm_star+kl", "palm_star"),
        ("full_graph+kl", "full_graph"),
    ):
        rows.append(
            [
                NAMES[policy] + " minus " + NAMES[reference],
                *[
                    fmt(
                        paired_values(
                            fault_values(fault, policy, kind), fault_values(fault, reference, kind)
                        )
                    )
                    for kind in FAULT_CLASSES
                ],
            ]
        )
    text += [
        table(
            "B4 paired absolute-success differences, percentage points",
            ["Paired contrast", *fault_headers[1:]],
            rows,
        ),
        "",
        "## Empirical Jacobian sensitivity",
        "",
        (
            "The same 240 archived healthy T1 states are used for every Block actor. "
            "Each source's off-source private blocks are stacked before taking its "
            "per-state Frobenius norm; states and sources are then averaged. Units are "
            "post-tanh action per frozen training SD before input clipping. The sampled "
            "Jacobian is not a global finite-fault or closed-loop Lipschitz certificate. "
            "All per-seed 6×6 private/tactile mean and RMS matrices remain in the fault log."
        ),
        "",
    ]
    rows = []
    for policy in available_policies(fault, "BlockRotateZ"):
        records = fault["BlockRotateZ", policy]
        values = [row["jacobian"]["mean_off_source_private_norm"] for row in records]
        rms = [row["jacobian"]["rms_off_source_private_norm"] for row in records]
        rows.append([NAMES[policy], fmt(values, 1, 6), fmt(rms, 1, 6)])
    text += [
        table(
            "Block private-input off-source Jacobian norms",
            ["Policy", "Mean norm ± SD", "RMS norm ± SD"],
            rows,
        ),
        "",
        "## Deployment budgets and measured response latency",
        "",
        (
            "Parameters count the deployed Actor only, including both Gaussian heads. "
            "Dense FLOPs count two operations per multiply-add; communication charges "
            "each active directed edge. Centralized observation transport is excluded "
            "from Monolithic's zero explicit-message count. The 1/3 message ratio compares "
            "MST with Full-Graph, while the approximately 1/13 parameter ratio compares "
            "one graph node with the monolithic controller; it is not a total-network ratio."
        ),
        "",
    ]
    rows, architecture_groups = [], {}
    for policy in POLICIES:
        candidates = [(task, healthy[task, policy]) for task in TASKS if (task, policy) in healthy]
        if not candidates:
            continue
        counts = candidates[0][1][0]["compute"]
        for _, records in candidates:
            for row in records:
                for key in (
                    "nodes",
                    "total_parameters",
                    "deterministic_flops",
                    "communication_scalars",
                ):
                    if row["compute"][key] != counts[key]:
                        raise ValueError(f"Deployment architecture differs within {policy}")
        rows.append(
            [
                NAMES[policy],
                f"{counts['max_node_parameters']:,} / {counts['total_parameters']:,}",
                f"{counts['max_node_deterministic_flops']:,} / {counts['deterministic_flops']:,}",
                counts["communication_scalars"],
                counts["communication_bits"],
                f"{25 * counts['communication_bits']:,}",
            ]
        )
        key = json.dumps(counts["nodes"], sort_keys=True)
        entry = architecture_groups.setdefault(key, {"policies": [], "nodes": counts["nodes"]})
        entry["policies"].append(NAMES[policy])
    text += [
        table(
            "Actor deployment resources at official 25 Hz",
            [
                "Policy",
                "Max-node / total params",
                "Max-node / total FLOPs",
                "Scalars/step",
                "Bits/step",
                "Bits/s",
            ],
            rows,
        ),
        "",
    ]
    for entry in architecture_groups.values():
        text += ["Node accounting for " + ", ".join(entry["policies"]) + ".", ""]
        rows = [
            [
                node,
                values["parameters"],
                values["useful_parameters"],
                values["deterministic_flops"],
                values["useful_deterministic_flops"],
            ]
            for node, values in entry["nodes"].items()
        ]
        text += [
            table(
                "Allocated and useful per-node actor costs",
                ["Node", "Allocated params", "Useful params", "Dense FLOPs", "Useful FLOPs"],
                rows,
            ),
            "",
        ]
    rows = []
    for task in TASKS:
        for policy in available_policies(healthy, task):
            records = healthy[task, policy]
            timings = []
            for device in ("cpu", "cuda"):
                values = [
                    row.get("profiles", {}).get(device, {}).get("mean_forward_ms")
                    for row in records
                ]
                timings.append(
                    fmt(values, 1, 6)
                    if all(value is not None for value in values)
                    else "not measured"
                )
            rows.append([task, NAMES[policy], *timings])
    text += [
        (
            "Latency is synchronized eager Actor-only batch-1 inference on already normalized "
            "device-resident inputs, measured with the same scope and device for every model. "
            "It excludes observation preparation, host transfers, simulation and training. "
            "Hardware, warmups and repeats are recorded per checkpoint."
        ),
        "",
        table(
            "Same-device actor response latency",
            ["Task", "Policy", "CPU ms ± SD", "GPU ms ± SD"],
            rows,
        ),
        "",
        "## Interaction and reused-teacher accounting",
        "",
    ]
    new_total = (
        ledger["new_student_training_steps"]
        + ledger["new_student_internal_eval_steps"]
        + ledger["new_frozen_evaluation_steps"]
    )
    rows = [
        ["New T3 student training", f"{ledger['new_student_training_steps']:,}"],
        ["New T3 internal validation/holdout", f"{ledger['new_student_internal_eval_steps']:,}"],
        ["New T3 frozen B4/B5 evaluation", f"{ledger['new_frozen_evaluation_steps']:,}"],
        ["Total new T3 environment interactions", f"{new_total:,}"],
        ["Reused T2 student training", f"{ledger['reused_t2_student_training_steps']:,}"],
        ["Reused T2 internal validation/holdout", f"{ledger['reused_t2_internal_eval_steps']:,}"],
        ["Reused archived frozen evaluations", f"{ledger['reused_frozen_evaluation_steps']:,}"],
        [
            "Unique existing teachers used by KL",
            f"{ledger['unique_reused_teacher_training_steps']:,}",
        ],
        [
            "Inherited T1 topology-design teachers (overlaps KL teachers)",
            f"{ledger['inherited_topology_design_teacher_steps']:,}",
        ],
        [
            "Logical teacher references across 15 students (not new steps)",
            f"{ledger['logical_teacher_references_across_students']:,}",
        ],
        [
            "All 15 students' training interactions",
            f"{ledger['total_student_training_steps_in_cohort']:,}",
        ],
        [
            "Archived Phase 1 baseline actor training in this cohort",
            f"{ledger['historical_phase1_baseline_training_steps']:,}",
        ],
        [
            "Distinct training interactions of all 51 cohort actors",
            f"{ledger['distinct_cohort_actor_training_steps']:,}",
        ],
    ]
    text += [
        table("T3 interaction ledger", ["Quantity", "Interactions"], rows),
        "",
        (
            f"The {ledger['new_training_runs']} new runs used {ledger['new_gradient_updates']:,} "
            f"gradient batches. Their logged elapsed times sum to "
            f"{ledger['new_training_elapsed_s_sum'] / 3600:.3f} hours, including internal "
            "evaluation; concurrent jobs mean this sum is not host elapsed time. Each KL "
            "cell reports 1M inherited same-seed teacher interactions plus 1M student "
            "interactions. Teachers are shared across ablations. The six unique teachers "
            "are also the teachers used for T1 graph design, so these inherited categories "
            "overlap and must not be added as fresh training. Baseline Phase 1 training "
            "is archival and is not charged as new T3 work."
        ),
        "",
        (
            f"The full comparison cohort contains {ledger['cohort_baselines']} archived "
            f"Phase 1 baseline actors and {ledger['cohort_students']} KL students. Summing "
            "each distinct checkpoint's verified `actor_training_steps` gives "
            f"{ledger['historical_phase1_baseline_training_steps'] / 1e6:g}M historical "
            "baseline training interactions plus "
            f"{ledger['total_student_training_steps_in_cohort'] / 1e6:g}M student training "
            "interactions, or "
            f"{ledger['distinct_cohort_actor_training_steps'] / 1e6:g}M distinct cohort "
            "actor-training interactions. The six KL/design teachers are already among "
            "those baseline checkpoints and add no extra actor-training interactions "
            "to that total. This total describes actor training, not uncounted historical "
            "baseline validation. T2 Run 1 and Run 4 (spectral normalization) are outside "
            "this 51-actor cohort; their separate experiment costs are retained in the "
            "[accepted T2 report](summary_t2.md)."
        ),
        "",
        (
            "Topology-design provenance is taken from the T3 manifest and frozen T1 "
            "calibration. The unchanged trainer writes "
            "`sample_budget.topology_design_inherited_teacher_steps=0` when its topology "
            "name is the canonical `palm_star`; its older field recognizes the explicit "
            "`jacobian_mst_block` alias used by the reused T2 student. This naming detail "
            "does not mean that the new Palm-Star/MST cells have no inherited design cost. "
            "Their manifest records the three 1M-step same-task teachers used for graph "
            "design, shared by the three seeds. Across both tasks the inherited design "
            "history is 6M teacher interactions, exactly overlapping the six existing KL "
            "teachers. These are neither six additional new runs nor a cost to add once "
            "per student. Frozen training logs are retained unchanged."
        ),
        "",
        "## Separate T2 spectral-normalization ablation",
        "",
        (
            "This section retains the accepted seed-42 results unchanged. It is not a "
            "three-seed T3 comparison, and the absence of benefit does not prove that "
            "structural sparsity is universally sufficient for fault tolerance."
        ),
        "",
    ]
    t2_rows = {row["metadata"]["run_name"]: row for row in t2["runs"]}
    rows = []
    for name, label in (
        ("t2_block_mst_distill_s42", "MST + KL"),
        ("t2_block_mst_distill_specnorm_s42", "MST + KL + SN"),
    ):
        row = t2_rows[name]
        vals = row["fault_aggregate"]
        rows.append(
            [
                label,
                f"{100 * row['healthy_b5']['success_rate']:.2f}",
                f"{100 * vals['none']['success_rate']:.2f}",
                f"{100 * vals['touch_noise:4.0']['success_rate']:.2f}",
                f"{100 * vals['touch_noise:4.0']['retention_ratio']:.2f}",
                f"{row['jacobian']['mean_off_source_private_norm']:.6f}",
            ]
        )
    text += [
        table(
            "T2 seed-42 spectral ablation only",
            [
                "Actor",
                "B5 healthy %",
                "B4 healthy %",
                "Noise 4 success %",
                "Noise 4 retention %",
                "Private norm",
            ],
            rows,
        ),
        "",
        "## Measured interpretation and figures",
        "",
    ]
    for task in TASKS:
        palm = healthy_values(healthy, task, "palm_star+kl")
        thumb = healthy_values(healthy, task, "thumb_star+kl")
        delta = paired_values(palm, thumb)
        relation = "higher" if np.mean(delta) > 0 else "lower" if np.mean(delta) < 0 else "equal"
        consistent = all(value > 0 for value in delta)
        text += [
            f"On {task}, MST/Palm-Star + KL has {relation} mean B5 success than "
            f"Thumb-Star + KL: paired difference {fmt(delta)} pp. "
            f"A positive palm-minus-thumb difference holds in "
            f"{sum(value > 0 for value in delta)}/3 training seeds. "
            + (
                "This agrees with the T1 lower palm cut across all measured seeds."
                if consistent
                else "The lower T1 palm cut does not imply a stable "
                "per-seed success ordering in this experiment."
            ),
            "",
        ]
    for reference in ("monolithic_mlp", "full_graph+kl"):
        differences = {
            kind: paired_values(
                fault_values(fault, "palm_star+kl", kind), fault_values(fault, reference, kind)
            )
            for kind in FAULT_CLASSES
        }
        wins = [kind for kind, values in differences.items() if np.mean(values) > 0]
        losses = [kind for kind, values in differences.items() if np.mean(values) < 0]
        text += [
            (
                f"Against {NAMES[reference]}, MST/Palm-Star + KL has higher mean absolute "
                f"B4 success in {len(wins)}/{len(FAULT_CLASSES)} conditions (including healthy). "
                f"Conditions with lower means: "
                f"{', '.join(FAULT_NAMES[kind] for kind in losses) if losses else 'none'}. "
                f"At noise σ=4, the paired difference is "
                f"{fmt(differences['touch_noise:4.0'])} pp. "
                "These descriptive three-seed outcomes do not establish universal dominance."
            ),
            "",
        ]
    text += [
        (
            "Figure 6 uses the frozen T1 RMS coupling scores and only the five Phase 1 graph "
            "baselines; Monolithic is not assigned an invented graph cut. The derived MST "
            "equals the existing Palm-Star in both tasks. The historical mean-norm sensitivity "
            "is retained in the T1 log but does not select T3 graphs. Figure 7 uses B4 healthy "
            "and faults on its left, and the distinct B5 healthy schedule plus B4 σ=4 on its right."
        ),
        "",
        "![Theory cut alignment](figures/fig6_theory_cut_alignment.png)",
        "",
        "[Single-page PDF](figures/fig6_theory_cut_alignment.pdf)",
        "",
        "![Closed-loop comparison](figures/fig7_closed_loop_showdown.png)",
        "",
        "[Single-page PDF](figures/fig7_closed_loop_showdown.pdf)",
        "",
        "## Reproducibility",
        "",
        (
            "Rebuild this report and both figures with `uv run python scripts/t3_render_results.py` "
            "after the complete evaluation and profiling logs exist. LaTeX tables require "
            "`graphicx` for `\\resizebox`. Figure sidecars record source and output SHA256 hashes, "
            "the exact plotted values, 300 DPI metadata, and one-page PDF checks. "
            "All inherited b0-b5, t1 and t2 artifacts remain unchanged."
        ),
        "",
        (
            "[B5 matrix](logs/t3_matrix.json) · [Fault outcomes and Jacobians]"
            "(logs/t3_fault_tolerance.json) · [Training inventory](logs/t3_training_manifest.json) · "
            "[T1 calibration](logs/t1_jacobian_topology.json) · [T2 ablation](logs/t2_seed42_gate.json)"
        ),
        "",
    ]
    return "\n".join(text), ledger


def save_figure6_record(panels, figure, theory_path, b5_path):
    """Keep the standalone provenance synchronized whenever final fig6 is regenerated."""
    save_json(
        LOGS / "t3_figure6.json",
        {
            "sources": {str(path): digest(path) for path in (theory_path, b5_path)},
            "panels": panels,
            "figure": figure,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure6-only", action="store_true")
    args = parser.parse_args()
    theory_path, b5_path = LOGS / "t1_jacobian_topology.json", LOGS / "b5_reevaluation.json"
    theory = load(theory_path)
    panels = figure6_data(theory, load(b5_path))
    if args.figure6_only:
        save_figure6_record(panels, render_figure6(panels), theory_path, b5_path)
        print("Rendered fig6 from verified T1/B5 measurements; visual inspection remains required.")
        return
    matrix_path, fault_path = LOGS / "t3_matrix.json", LOGS / "t3_fault_tolerance.json"
    training_path, t2_path = LOGS / "t3_training_manifest.json", LOGS / "t2_seed42_gate.json"
    runtime_path = LOGS / "t3_runtime_environment.json"
    legacy_runtime_path, preflight_path = (
        LOGS / "t1_runtime_environment.json",
        LOGS / "t3_preflight.json",
    )
    matrix, faults = load(matrix_path), load(fault_path)
    healthy_groups, fault_groups = grouped_runs(matrix), grouped_runs(faults)
    training, t2 = load(training_path), load(t2_path)
    report, ledger = report_text(
        matrix,
        faults,
        training,
        theory,
        t2,
        load(runtime_path),
        load(legacy_runtime_path),
        load(preflight_path),
    )
    showdown = figure7_data(healthy_groups, fault_groups)
    figures = {"fig6": render_figure6(panels), "fig7": render_figure7(showdown)}
    save_figure6_record(panels, figures["fig6"], theory_path, b5_path)
    SUMMARY.write_text(report)
    sources = (
        theory_path,
        b5_path,
        matrix_path,
        fault_path,
        training_path,
        t2_path,
        runtime_path,
        legacy_runtime_path,
        preflight_path,
    )
    save_json(
        LOGS / "t3_figures.json",
        {
            "sources": {str(path): digest(path) for path in sources},
            "figure6_data": panels,
            "figure7_data": showdown,
            "figures": figures,
            "budget": ledger,
            "report": {"path": str(SUMMARY), "sha256": digest(SUMMARY)},
            "visual_inspection": "Required on the final rendered PDF pages and PNGs before delivery",
        },
    )
    print("Rendered final T3 report and both 300-DPI/one-page figures from measured logs.")


if __name__ == "__main__":
    main()
