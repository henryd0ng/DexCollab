"""Launch only the authorized T3 fixed-budget students; reuse accepted T2 cells verbatim."""

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from t3_protocol import (
    MANIFEST,
    ROOT,
    assert_hashes,
    build_training_manifest,
    expected_args,
    validate_student,
)


def save(document):
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(MANIFEST)


def command(row, protocol, device):
    if row["reused_training"] or not row["run_name"].startswith("t3_"):
        raise ValueError("Archived T2 students may never be passed to the trainer")
    args = expected_args(row, protocol)
    invocation = ["uv", "run", "python", "-u", "scripts/train_shadow.py"]
    for key, value in args.items():
        if isinstance(value, bool):
            if value:
                invocation.append("--" + key.replace("_", "-"))
        else:
            invocation.extend(("--" + key.replace("_", "-"), str(value)))
    invocation.extend(("--run-name", row["run_name"], "--device", device))
    return invocation


def artifact_exists(row):
    return (
        any(Path(row[key]).exists() for key in ("log", "checkpoint", "trajectories"))
        or (Path("results/logs") / f"{row['run_name']}.console").exists()
    )


def reconcile_manifest(args):
    fresh = build_training_manifest()
    if MANIFEST.exists():
        document = json.loads(MANIFEST.read_text())
        for key in (
            "schema_version",
            "protocol",
            "task_models",
            "training_seeds",
            "source_artifact_sha256",
            "training_source_sha256",
            "teachers",
            "mst_selections",
            "planned_budget",
        ):
            if document[key] != fresh[key]:
                raise ValueError(f"T3 manifest differs from frozen source/protocol: {key}")
        if [row["cell_id"] for row in document["runs"]] != [
            row["cell_id"] for row in fresh["runs"]
        ]:
            raise ValueError("Existing T3 manifest contains different student cells")
        fixed = (
            "run_name",
            "task",
            "model",
            "checkpoint_model",
            "seed",
            "source_stage",
            "reused_training",
            "log",
            "checkpoint",
            "trajectories",
            "teacher_checkpoint",
            "teacher_sha256",
            "teacher_training_steps",
            "new_training_steps_planned",
            "inherited_topology_design_steps",
        )
        for row, expected in zip(document["runs"], fresh["runs"], strict=True):
            if any(row[key] != expected[key] for key in fixed):
                raise ValueError(f"Changed T3 cell definition: {row['cell_id']}")
    else:
        document = fresh
        document["created_from_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        document["scheduler_invocations"] = []
    for row in document["runs"]:
        if validate_student(row, document["protocol"]):
            continue
        if row["reused_training"]:
            raise ValueError("A protected reused T2 run became incomplete")
        row["status"] = "incomplete" if artifact_exists(row) else "pending"
    document["complete"] = all(row["status"] == "complete" for row in document["runs"])
    document["scheduler_invocations"].append(
        {
            "started_unix_s": time.time(),
            "max_simultaneous_trainers": args.jobs,
            "device": args.device,
            "manifest_only": args.manifest_only,
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "LD_LIBRARY_PATH",
                    "MUJOCO_GL",
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                )
            },
        }
    )
    save(document)
    return document


def schedule(args, document, lock_fd):
    pending = [row for row in document["runs"] if row["status"] != "complete"]
    if any(row["status"] == "incomplete" for row in pending):
        names = [row["run_name"] for row in pending if row["status"] == "incomplete"]
        raise RuntimeError(f"Incomplete evidence is preserved and will not be overwritten: {names}")
    active = {}
    failures = []
    while pending or active:
        for process, (row, console) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            console.close()
            del active[process]
            row["process_returncode"] = code
            row["finished_unix_s"] = time.time()
            try:
                if code or not validate_student(row, document["protocol"]):
                    raise RuntimeError(f"Student failed or incomplete: {row['run_name']}")
                print(
                    f"Completed {row['run_name']}: holdout={row['holdout_success']:.3f}, "
                    f"elapsed={row['elapsed_s']:.1f}s",
                    flush=True,
                )
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                row["status"] = "failed"
                row["failure"] = str(exc)
                failures.append(str(exc))
            save(document)
        while pending and len(active) < args.jobs and not failures:
            assert_hashes(document["training_source_sha256"])
            assert_hashes(document["source_artifact_sha256"])
            row = pending.pop(0)
            if artifact_exists(row):
                raise RuntimeError(f"Refusing to overwrite an existing student: {row['run_name']}")
            invocation = command(row, document["protocol"], args.device)
            console_path = Path("results/logs") / f"{row['run_name']}.console"
            console = console_path.open("x")
            try:
                process = subprocess.Popen(
                    invocation,
                    stdout=console,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock_fd,),
                    env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                )
            except BaseException:
                console.close()
                raise
            row.update(
                status="training",
                command=invocation,
                process_id=process.pid,
                launched_unix_s=time.time(),
                console=str(console_path),
            )
            active[process] = row, console
            save(document)
            print(
                f"Started {row['run_name']} (PID {process.pid}; active={len(active)}/{args.jobs})",
                flush=True,
            )
        if failures and not active:
            break
        if active:
            time.sleep(0.5)
    document["complete"] = all(row["status"] == "complete" for row in document["runs"])
    document["actual_training_budget"] = {
        "new_completed_student_steps": sum(
            row.get("steps", 0)
            for row in document["runs"]
            if not row["reused_training"] and row["status"] == "complete"
        ),
        "reused_student_steps": sum(
            row.get("steps", 0)
            for row in document["runs"]
            if row["reused_training"] and row["status"] == "complete"
        ),
        "new_completed_updates": sum(
            row.get("updates", 0)
            for row in document["runs"]
            if not row["reused_training"] and row["status"] == "complete"
        ),
        "new_internal_evaluation_steps": sum(
            row.get("eval_steps", 0)
            for row in document["runs"]
            if not row["reused_training"] and row["status"] == "complete"
        ),
        "reused_internal_evaluation_steps": sum(
            row.get("eval_steps", 0)
            for row in document["runs"]
            if row["reused_training"] and row["status"] == "complete"
        ),
        "summed_new_training_wall_s": sum(
            row.get("elapsed_s", 0)
            for row in document["runs"]
            if not row["reused_training"] and row["status"] == "complete"
        ),
        "wall_time_note": "Summed run time includes internal evaluations and overlaps when jobs=2.",
    }
    save(document)
    if failures:
        raise RuntimeError("; ".join(failures))
    print("T3 training complete: 13 new students + 2 unchanged T2 students.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        document = reconcile_manifest(args)
        print(
            f"T3 inventory: {sum(row['status'] == 'complete' for row in document['runs'])}/15 "
            "completed; 13 new runs authorized.",
            flush=True,
        )
        if not args.manifest_only:
            schedule(args, document, lock.fileno())


if __name__ == "__main__":
    main()
