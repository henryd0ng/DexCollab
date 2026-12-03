"""Write the Route B report from complete evaluation logs, with matching LaTeX tables."""

import json
from pathlib import Path

import numpy as np

LOGS = Path("results/logs")
MODELS = {
    "monolithic_mlp": "Monolithic-MLP",
    "full_graph": "Full-Graph-GNN",
    "palm_star": "Palm-Hub-Star",
    "thumb_star": "Thumb-Star",
    "adjacent_chain": "Adjacent-Chain",
    "no_comm": "No-Comm",
}


def load(name):
    return json.loads((LOGS / name).read_text())


def avg_sd(values, scale=100, places=1):
    x = np.asarray(values) * scale
    return f"{x.mean():.{places}f} ± {x.std(ddof=1):.{places}f}"


def latex(text):
    for ch in ("&", "%", "_", "#"):
        text = text.replace(ch, "\\" + ch)
    return text.replace("±", r"$\pm$").replace("Δ", r"$\Delta$").replace("σ", r"$\sigma$")


def table(title, headers, rows):
    """Use one data grid for both representations, with a copyable standalone LaTeX float."""
    grid = [[str(c) for c in row] for row in rows]
    if any(len(row) != len(headers) for row in grid):
        raise ValueError(f"Ragged report table: {title}")

    def md(row):
        return "| " + " | ".join(row) + " |"

    lines = [
        md(headers),
        md(["---", *["---:"] * (len(headers) - 1)]),
        *map(md, grid),
        "",
        "<details><summary>Copy LaTeX table</summary>",
        "",
        "```latex",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + latex(title) + "}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\hline",
        " & ".join(map(latex, headers)) + r" \\",
        r"\hline",
    ]
    lines.extend(" & ".join(map(latex, row)) + r" \\" for row in grid)
    lines.extend([r"\hline", r"\end{tabular}}", r"\end{table*}", "```", "", "</details>"])
    return "\n".join(lines)


def inventory(reeval, reports):
    if not reeval["complete"]:
        raise ValueError("B5 reevaluation is incomplete")
    all_rows = reeval["runs"]
    by_name = {r["run_name"]: r for r in all_rows}
    baselines = {}
    for path in sorted(Path(r["log"]) for r in all_rows if r["milestone"] == "B2"):
        data = [json.loads(s) for s in path.read_text().splitlines()]
        if data[-1]["event"] == "holdout":
            baselines[path.stem] = data[-1]
    original = {r["run_name"]: r for report in reports for r in report["runs"]}
    if len(by_name) != len(all_rows) or set(by_name) != {*original, *baselines}:
        raise ValueError("Final checkpoint inventory differs between training and reevaluation")
    for name, row in by_name.items():
        scores = row["episode_final_success"]
        if (
            len(scores) != row["episodes"]
            or sum(scores) != row["successes"]
            or any(v not in (0, 1) for v in scores)
            or row["success_rate"] != row["successes"] / row["episodes"]
        ):
            raise ValueError(f"B5 evaluation and its outcomes disagree for {name}")
        if name in original:
            trained = original[name]
            if trained["checkpoint_sha256"] != row["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint mismatch for {name}")
            keys = ("model", "obs_regime", "mask_touch", "seed", "env_id")
            if (
                any(trained[k] != row[k] for k in keys)
                or row["steps"] != trained["holdout"]["steps"]
            ):
                raise ValueError(f"Evaluation condition changed for {name}")
        elif row["steps"] != baselines[name]["steps"]:
            raise ValueError(f"B2 evaluation budget differs for {name}")
    if {(r["first_seed"], r["episodes"]) for r in all_rows} != {
        (reeval["protocol"]["first_seed"], reeval["protocol"]["episodes"])
    }:
        raise ValueError("B5 comparisons require a common episode schedule")
    return by_name, baselines


def cohort(report, reevaluated):
    scores = {}
    table_rows = []
    for c in report["cells"]:
        key = (c["model"], c["obs_regime"], c["mask_touch"])
        matching = sorted(
            (r for r in report["runs"] if (r["model"], r["obs_regime"], r["mask_touch"]) == key),
            key=lambda r: r["seed"],
        )
        if [r["seed"] for r in matching] != report["seeds"]:
            raise ValueError(f"Missing or duplicate seed for {key}")
        scores[key] = np.asarray([reevaluated[r["run_name"]]["success_rate"] for r in matching])
        vals = scores[key]
        regime = "S masked" if key[2] else "S" if key[1] == "shared" else "H"
        table_rows.append(
            [
                MODELS[key[0]],
                regime,
                avg_sd(c["success_rate"]["values"]),
                avg_sd(vals),
                " / ".join(f"{x * 100:g}" for x in vals),
                avg_sd(c["normalized_auc"]["values"], 1, 3),
            ]
        )
    return scores, table_rows


def evaluate_contrasts(scores):
    def values(m, regime="shared", mask=False):
        return scores[m, regime, mask]

    pairs = {}
    for star in ("palm_star", "thumb_star"):
        for peer in ("adjacent_chain", "full_graph"):
            pairs[f"{MODELS[star]} minus {MODELS[peer]} (S)"] = values(star) - values(peer)
    base = values("full_graph") - values("no_comm")
    pairs["Full minus No-Comm (S)"] = base
    if ("full_graph", "hub_only", False) in scores:
        for reg, masked, label in (("hub_only", False, "H"), ("shared", True, "S masked")):
            gap = values("full_graph", reg, masked) - values("no_comm", reg, masked)
            pairs[f"Full minus No-Comm ({label})"] = gap
            pairs[f"Change in graph gap ({label} minus S)"] = gap - base
    return pairs


def fault_section(fault):
    if not fault["complete"]:
        raise ValueError("B4 frozen fault evaluation incomplete")
    by_key = {(r["model"], r["fault_class"]): r for r in fault["model_by_fault_class"]}
    labels = {
        "none": "Healthy",
        "lock_finger": "Lock",
        "touch_noise:0.5": "Noise 0.5",
        "touch_noise:1.0": "Noise 1",
        "touch_noise:2.0": "Noise 2",
        "touch_dropout": "Dropout",
    }
    absolute, paired = [], []
    for model, name in MODELS.items():
        cell = [name]
        for condition in labels:
            rec = by_key[model, condition]
            cell.append(
                f"{100 * rec['success_rate']['mean']:.1f} / {100 * rec['retention_ratio']['mean']:.1f}"
            )
        absolute.append(cell)
        if model != "monolithic_mlp":
            paired.append(
                [name]
                + [
                    avg_sd(by_key[model, c]["retention_ratio"]["delta_vs_monolithic_per_seed"])
                    for c in labels
                    if c != "none"
                ]
            )
    high_noise = [
        by_key[m, "touch_noise:2.0"]["retention_ratio"]["delta_vs_monolithic_mean"] * 100
        for m in ("palm_star", "thumb_star", "adjacent_chain")
    ]
    lock = [
        by_key[m, "lock_finger"]["retention_ratio"]["delta_vs_monolithic_mean"] * 100
        for m in ("palm_star", "thumb_star", "adjacent_chain")
    ]
    return [
        "## H3 · Zero-shot faults on BlockRotateZ",
        (
            "Each cell gives **absolute success / healthy retention** in percent. For each frozen S/native "
            "checkpoint, fault success is divided by its own healthy success on identical episodes. "
            "Locks average four non-thumb fingers. Noise and dropout average five fingers before averaging "
            "training seeds. A retention above 100% is possible on these finite paired episodes."
        ),
        table(
            "Frozen fault evaluation (absolute success / healthy retention, %)",
            ["Model", *labels.values()],
            absolute,
        ),
        (
            "Retention difference versus Monolithic-MLP on the same seed and fault class, "
            "in percentage points (mean ± seed SD)."
        ),
        (
            f"For the two stars and the chain, retention differences versus Monolithic-MLP ranged "
            f"from {min(lock):+.1f} to {max(lock):+.1f} points on actuator locks, and "
            f"from {min(high_noise):+.1f} to {max(high_noise):+.1f} at noise σ = 2."
        ),
        table(
            "Paired retention differences versus the centralized policy (percentage points)",
            ["Graph policy", *list(labels.values())[1:]],
            paired,
        ),
        (
            "Interpret these relative scores alongside absolute success and the measured private-input "
            "Jacobians. The zero blocks describe one policy decision. Physical contact propagates changes "
            "through subsequent states. [Fault episodes](logs/b4_fault_tolerance.json) · "
            "[Sensitivity and probes](logs/b4_theory.json) · [Fault figure](figures/fig4_fault_tolerance.pdf)"
        ),
    ]


def budget(reports, baselines, fault, rows):
    census = []

    def add(label, n, steps, updates, ev, elapsed):
        census.append(
            [label, str(n), f"{steps:,}", f"{updates:,}", f"{ev:,}", f"{elapsed / 3600:.3f}"]
        )

    b2 = list(baselines.values())
    add(
        "B2 training",
        len(b2),
        sum(r["steps"] for r in b2),
        sum(r["updates"] for r in b2),
        sum(r["eval_steps"] for r in b2),
        sum(r["elapsed_s"] for r in b2),
    )
    b2_ver = [load(p.name) for p in sorted(LOGS.glob("b2_checkpoint_eval_*.json"))]
    add(
        "B2 frozen checks",
        len(b2_ver),
        0,
        0,
        sum(r["eval_interactions"] for r in b2_ver),
        sum(r["elapsed_s"] for r in b2_ver),
    )
    for report in reports:
        rr = report["runs"]
        add(
            report["task"] + " matrix",
            len(rr),
            sum(r["holdout"]["steps"] for r in rr),
            sum(r["updates"] for r in rr),
            sum(r["eval_steps"] for r in rr),
            sum(r["elapsed_s"] for r in rr),
        )
    add(
        "B4 frozen faults",
        len(fault["runs"]),
        0,
        0,
        sum(r["episodes"] for r in fault["runs"]) * fault["protocol"]["horizon"],
        sum(r["elapsed_s"] for r in fault["runs"]),
    )
    add(
        "B5 frozen reevaluation",
        len(rows),
        0,
        0,
        sum(r["episodes"] for r in rows) * reports[0]["protocol"]["horizon"],
        sum(r["elapsed_s"] for r in rows),
    )
    partial = []
    for r in reports[0]["runs"]:
        for old in r.get("previous_attempts", []):
            path = Path(old["log"])
            if path.is_file():
                events = [json.loads(s) for s in path.read_text().splitlines()]
                last = events[-1]
                partial.append(
                    f"{last['steps']:,} training steps, {last['updates']:,} updates, "
                    f"{sum(e.get('episodes', 0) for e in events) * reports[0]['protocol']['horizon']:,} eval steps "
                    f"and {last['elapsed_s']:.2f} s through the last recorded validation"
                )
    return [
        "## Interaction and time budgets",
        table(
            "Route B run accounting",
            ["Phase", "Runs / cases", "Train steps", "Grad. batches", "Eval steps", "Sum hours"],
            census,
        ),
        "Hours sum recorded run durations. Training includes internal validation and holdout. "
        "Some processes ran concurrently. Profiling, probes, the B0 simulator benchmark and rendering "
        "are outside this table."
        + (
            " An interrupted B3 attempt additionally consumed at least " + "; ".join(partial) + "."
            if partial
            else ""
        ),
    ]


def main():
    block, egg, fault, b5 = (
        load(n)
        for n in (
            "b3_metrics.json",
            "b4_egg_metrics.json",
            "b4_fault_tolerance.json",
            "b5_reevaluation.json",
        )
    )
    by_name, baselines = inventory(b5, (block, egg))
    grouped, comparisons = {}, {}
    tables = {}
    for report in (block, egg):
        grouped[report["task"]], tables[report["task"]] = cohort(report, by_name)
        comparisons[report["task"]] = evaluate_contrasts(grouped[report["task"]])
    rows = b5["runs"]
    shared = {
        task: {model: conditions[model, "shared", False].mean() for model in MODELS}
        for task, conditions in grouped.items()
    }
    matrix_gap = comparisons["BlockRotateZ"]
    native = shared["BlockRotateZ"]
    egg_native = shared["EggRotate"]
    across = {m: (egg_native[m] - native[m]) * 100 for m in MODELS}
    p = rows[0]
    first = p["first_seed"]
    n = p["episodes"]
    summaries = [
        "# DexCollab · Route B results",
        (
            f"The final frozen evaluation ran {len(rows)} official Shadow Hand checkpoints for {n} "
            f"episodes each (reset seeds {first}–{first + n - 1}). The deterministic mean action was "
            "applied at every 25 Hz decision. Success is the official final-step flag at step 100. "
            "S grants all nodes object pose and goal. H grants them only to the palm/wrist. S masked "
            "also zeros native touch at the actor. All conditions retain native MuJoCo contact physics."
        ),
        (
            f"On BlockRotateZ with shared goals and native touch, Monolithic-MLP reached "
            f"**{native['monolithic_mlp']:.1%}** and Full-Graph-GNN reached **{native['full_graph']:.1%}**. "
            f"Palm-Hub-Star and Thumb-Star reached {native['palm_star']:.1%} and {native['thumb_star']:.1%}. "
            f"Adjacent-Chain reached {native['adjacent_chain']:.1%} and No-Comm reached {native['no_comm']:.1%}."
        ),
        "## Centralized learnability gate",
        (
            "The three B2 runs used different budgets while establishing learnability. The B2 reload "
            "and B5 columns use independent fixed evaluation schedules. Ratios are successful / total episodes."
        ),
    ]
    b2_rows = []
    for name, r in baselines.items():
        current = by_name[name]
        ref = LOGS / f"b2_checkpoint_eval_s{current['seed']}.json"
        check = load(ref.name) if ref.is_file() else {}
        reload_score = (
            f"{check['successes']}/{check['episodes']}"
            if check.get("checkpoint_sha256") == current["checkpoint_sha256"]
            else "—"
        )
        b2_rows.append(
            [
                current["reward"].title(),
                current["seed"],
                f"{r['steps']:,}",
                f"{r['successes']}/{r['episodes']}",
                reload_score,
                f"{current['successes']}/{current['episodes']}",
            ]
        )
    summaries.append(
        table(
            "B2 centralized gate",
            ["Reward", "Seed", "Training steps", "Train holdout", "B2 reload", "B5"],
            b2_rows,
        )
    )
    seeds = block["seeds"]
    summaries.extend(
        [
            "## Fixed-budget policy comparisons",
            (
                f"Each matrix run used {block['steps_per_run']:,} training interactions. Percentages are means ± "
                "sample SD across independent training seeds. The three entries in the B5 seed column follow "
                f"seed order {' / '.join(map(str, seeds))}. AUC integrates logged validation success over "
                "training interactions and divides by the full budget. The LaTeX tables use the graphicx package."
            ),
        ]
    )
    columns = [
        "Model",
        "Condition",
        "Train holdout (%)",
        "B5 (%)",
        "B5 by seed (%)",
        "Validation AUC",
    ]
    for task, matrix_rows in tables.items():
        summaries.extend(
            [f"### {task}", table(f"{task} fixed-budget policy comparison", columns, matrix_rows)]
        )
    summaries.extend(
        [
            "## Paired tests of topology and visibility",
            (
                "Differences are computed within a training seed before averaging. Positive star-minus-chain "
                "values favor that star. For the gap change, a positive value means explicit communication "
                "gained value after hiding the goal or masking touch."
            ),
            table(
                "B5 paired success differences (percentage points)",
                ["Contrast", "BlockRotateZ", "EggRotate"],
                [
                    [
                        key,
                        avg_sd(diff),
                        avg_sd(comparisons["EggRotate"][key])
                        if key in comparisons["EggRotate"]
                        else "—",
                    ]
                    for key, diff in comparisons["BlockRotateZ"].items()
                ],
            ),
        ]
    )
    summaries.extend(
        [
            (
                f"On BlockRotateZ, restricting goal visibility changed the Full-minus-No-Comm gap by "
                f"{100 * matrix_gap['Change in graph gap (H minus S)'].mean():+.1f} percentage points, "
                f"and masking touch changed it by {100 * matrix_gap['Change in graph gap (S masked minus S)'].mean():+.1f}. "
                f"The corresponding original holdout changes were "
                f"{100 * block['contrasts']['H2.hub-only-minus-shared-gap']['success_rate']['mean']:+.1f} "
                f"and {100 * block['contrasts']['H2.masked-minus-shared-gap']['success_rate']['mean']:+.1f} points. "
                f"The stars used {next(c for c in block['cells'] if c['model'] == 'palm_star')['communication_scalars']} "
                f"FP32 scalars per step against {next(c for c in block['cells'] if c['model'] == 'full_graph')['communication_scalars']} "
                "in the full graph. No equivalence margin was preregistered."
            ),
            (
                f"After training on EggRotate, Full-Graph-GNN reached {egg_native['full_graph']:.1%} "
                f"({across['full_graph']:+.1f} points relative to BlockRotateZ). No-Comm reached "
                f"{egg_native['no_comm']:.1%} ({across['no_comm']:+.1f} points). The geometries use "
                "different official rotation goals, so this comparison combines object geometry and task definition."
            ),
        ]
    )
    summaries.extend(fault_section(fault))
    shared_costs = [
        c for c in block["cells"] if c["obs_regime"] == "shared" and not c["mask_touch"]
    ]
    summaries.extend(
        [
            "## Deployment budgets",
            (
                "Shared/native BlockRotateZ actors. Parameter counts include the stochastic policy heads. "
                "FLOPs count two operations per dense multiply-add in the deterministic actor. Graph counts "
                "include executed padding. Each frozen checkpoint was timed for 1,000 synchronized batch-one "
                f"forwards on the {shared_costs[0]['device_name']}."
            ),
            table(
                "Deterministic deployment budgets on the shared Block task",
                [
                    "Model",
                    "Max node / total params",
                    "Max node / total FLOPs",
                    "Bits / step",
                    "GPU ms",
                ],
                [
                    [
                        MODELS[c["model"]],
                        f"{c['max_node_parameters']:,} / {c['total_parameters']:,}",
                        f"{c['max_node_deterministic_flops']:,} / {c['deterministic_flops']:,}",
                        f"{c['communication_bits']:,}",
                        avg_sd(c["mean_forward_ms"]["values"], 1, 3),
                    ]
                    for c in shared_costs
                ],
            ),
        ]
    )
    summaries.extend(budget((block, egg), baselines, fault, rows))
    summaries.extend(
        [
            "## Interpretation and reproducibility",
            (
                f"The historical dense B2 pilot first acquired a checkpoint fingerprint at B5. "
                f"The evaluator compared the remaining {len(rows) - 1} final files against SHA-256 values "
                "archived during training or earlier frozen evaluation."
            ),
            (
                "The geometry comparison uses separately trained policies with the official goals and "
                "success criteria of each task. Three training seeds support descriptive differences. "
                "A shared evaluation episode schedule pairs conditions. It supplies no additional independent "
                "training replicates. The stars use a third of the full graph’s bandwidth. The masked-touch "
                "intervention determines the value of actor input under this training protocol; the held-out "
                "tactile probes measure predictive value for the next 40 ms rotation."
            ),
            (
                "The matrix tables include per-condition AUC, maximum-node/total parameters and dense FLOPs, "
                "message bits per step and same-device actor latency. Each figure is available in PDF and 300 DPI PNG. "
                "[Block matrix and device profiles](b3_matrix.md) · [Egg matrix and profiles](b4_egg_matrix.md) · "
                "[Five figures](figures/) · [B2 gate reload](logs/b2_checkpoint_eval_s43.json) · "
                "[Frozen B5 outcomes and SHA-256 hashes](logs/b5_reevaluation.json)"
            ),
            (
                "Rebuild the report from the complete logs with `uv run python scripts/render_summary.py`. "
                "Run `uv run python scripts/evaluate_all.py` to check the checkpoint inventory and complete the frozen reevaluation."
            ),
        ]
    )
    target = Path("results/summary.md")
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n\n".join(summaries) + "\n")
    tmp.replace(target)


if __name__ == "__main__":
    main()
