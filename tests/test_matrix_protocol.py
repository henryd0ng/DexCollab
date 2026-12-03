"""Check the experimental design without substituting simulated outcome data."""

import runpy
from collections import Counter
from pathlib import Path

import pytest


@pytest.mark.parametrize("task,cells", [("BlockRotateZ", 17), ("EggRotate", 6)])
def test_equal_budget_and_unique_cells(task, cells):
    runner = Path(__file__).resolve().parents[1] / "scripts" / "run_topology_matrix.py"
    matrix = runpy.run_path(str(runner))["protocol"](task)
    runs = matrix["runs"]
    assert matrix["protocol"]["early_stopping"] is False
    assert matrix["steps_per_run"] % (matrix["protocol"]["num_envs"] * 100) == 0
    assert Counter(run["seed"] for run in runs) == dict.fromkeys([42, 43, 44], cells)
    for key in ("cell", "run_name", "checkpoint", "log", "trajectories"):
        assert len({run[key] for run in runs}) == len(runs)
    for seed in matrix["seeds"]:
        conditions = Counter(
            (row["obs_regime"], row["mask_touch"]) for row in runs if row["seed"] == seed
        )
        expected = {("shared", False): 6}
        if task == "BlockRotateZ":
            expected.update({("shared", True): 6, ("hub_only", False): 5})
        assert conditions == expected
    assert not any(r["model"] == "monolithic_mlp" and r["obs_regime"] == "hub_only" for r in runs)


def test_scheduling_failure_drains_live_children_and_skips_pending(tmp_path, monkeypatch):
    """Exercise process orchestration with small shell-free jobs, outside experiment logs."""
    import json
    import subprocess
    import sys
    from types import SimpleNamespace

    runner = Path(__file__).resolve().parents[1] / "scripts" / "run_topology_matrix.py"
    schedule = runpy.run_path(str(runner))["schedule"]
    ctx = schedule.__globals__
    monkeypatch.setitem(ctx, "LOGS", tmp_path)
    monkeypatch.setitem(ctx, "CHECKPOINTS", tmp_path)
    started = []

    def start(args, run, matrix, lock_fd):
        started.append(run["run_name"])
        if run["cell"] == "fail":
            return subprocess.Popen([sys.executable, "-c", "raise SystemExit(2)"])
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import pathlib,sys,time; time.sleep(0.7); pathlib.Path(sys.argv[1]).touch()",
                str(tmp_path / "drained"),
            ]
        )

    monkeypatch.setitem(ctx, "start_training", start)
    runs = [
        {"cell": cell, "status": "pending", **ctx["run_paths"](cell)}
        for cell in ("fail", "drain", "later")
    ]
    path = tmp_path / "schedule.json"
    with pytest.raises(RuntimeError, match="fail did not finish"):
        schedule(SimpleNamespace(jobs=2, retry_incomplete=False), path, {"runs": runs}, 0)
    assert started == ["fail", "drain"] and (tmp_path / "drained").exists()
    assert [r["status"] for r in json.loads(path.read_text())["runs"]] == [
        "failed",
        "failed",
        "pending",
    ]


def test_retry_retains_console_only_attempts_and_skips_existing_names(tmp_path, monkeypatch):
    runner = Path(__file__).resolve().parents[1] / "scripts" / "run_topology_matrix.py"
    prepare = runpy.run_path(str(runner))["prepare_attempt"]
    ctx = prepare.__globals__
    monkeypatch.setitem(ctx, "LOGS", tmp_path)
    monkeypatch.setitem(ctx, "CHECKPOINTS", tmp_path)
    files = [tmp_path / "cell.console", tmp_path / "cell_retry1.pt"]
    for f in files:
        f.touch()
    run = {"cell": "cell", **ctx["run_paths"]("cell")}
    with pytest.raises(RuntimeError, match="Partial run"):
        prepare(run, False)
    prepare(run, True)
    assert run["run_name"] == "cell_retry2"
    assert [row["run_name"] for row in run["previous_attempts"]] == ["cell", "cell_retry1"]
    assert all(f.exists() for f in files)
