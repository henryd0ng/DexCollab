"""Run only the authorized T2 seed-42 four-cell ablation, strictly sequentially."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

TEACHER = "results/checkpoints/b3_block_shared_touch_monolithic_mlp_s42_retry1.pt"
CELLS = (
    ("t2_block_mst_s42", "jacobian_mst_block", False, False),
    ("t2_block_thumb_distill_s42", "thumb_star", True, False),
    ("t2_block_mst_distill_s42", "jacobian_mst_block", True, False),
    ("t2_block_mst_distill_specnorm_s42", "jacobian_mst_block", True, True),
)
MANIFEST = Path("results/logs/t2_training_manifest.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(document):
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    tmp.replace(MANIFEST)


def reconcile(row):
    log = Path(row["log"])
    if not log.exists():
        return False
    records = [json.loads(line) for line in log.read_text().splitlines()]
    if not records or records[-1]["event"] != "holdout":
        return False
    meta, final = records[0], records[-1]
    args = meta["args"]
    expected = {
        "model": row["model"],
        "seed": 42,
        "steps": 1000000,
        "fixed_budget": True,
        "obs_regime": "shared",
        "mask_touch": False,
        "task": "BlockRotateZ",
        "reward": "sparse",
        "msg_spectral_norm": row["msg_spectral_norm"],
    }
    if any(args.get(k) != v for k, v in expected.items()) or meta["hz"] != 25:
        raise ValueError(f"T2 protocol mismatch in {log}")
    if bool(args.get("teacher_ckpt")) != row["distill"]:
        raise ValueError("Unexpected teacher setting")
    if row["distill"] and (
        args["teacher_ckpt"] != TEACHER
        or args["distill_coef"] != 0.1
        or args["distill_end_steps"] != 500000
    ):
        raise ValueError("Changed registered distillation setting")
    if final["steps"] != 1000000 or final["updates"] != 123800:
        raise ValueError("Incomplete student budget or different update ratio")
    if digest(row["checkpoint"]) != final["checkpoint_sha256"]:
        raise ValueError("Final checkpoint differs from logged hash")
    row.update(
        status="trained",
        checkpoint_sha256=final["checkpoint_sha256"],
        trajectories_sha256=digest(row["trajectories"]),
        steps=final["steps"],
        updates=final["updates"],
        eval_steps=final["eval_steps"],
        holdout_success=final["success_rate"],
        elapsed_s=final["elapsed_s"],
    )
    return True


def drive(args, lock_fd):
    rows = [
        {
            "run_name": name,
            "model": model,
            "distill": distill,
            "msg_spectral_norm": sn,
            "seed": 42,
            "status": "pending",
            "log": f"results/logs/{name}.jsonl",
            "checkpoint": f"results/checkpoints/{name}.pt",
            "trajectories": f"results/checkpoints/{name}.trajectories.npz",
        }
        for name, model, distill, sn in CELLS
    ]
    doc = {
        "stage": "T2",
        "task": "BlockRotateZ",
        "control_hz": 25,
        "runs": rows,
        "teacher_checkpoint": TEACHER,
        "teacher_sha256": digest(TEACHER),
        "topology_calibration": "results/logs/t1_jacobian_topology.json",
        "topology_calibration_sha256": digest("results/logs/t1_jacobian_topology.json"),
        "student_training_steps_planned": 4000000,
        "reused_teacher_training_steps_unique": 1000000,
        "inherited_topology_design_teacher_steps": 6000000,
        "accounting": "4M new student steps; the same existing 1M teacher reused by three cells; "
        "T1 topology calibration separately used six existing 1M teachers.",
        "stage_t3_authorized": False,
        "complete": False,
    }
    if MANIFEST.exists():
        previous = json.loads(MANIFEST.read_text())
        for key in ("teacher_sha256", "topology_calibration_sha256"):
            if previous[key] != doc[key]:
                raise ValueError("Changed teacher or topology evidence")
    save(doc)
    if args.manifest_only:
        return
    for row in rows:
        if not reconcile(row):
            console = Path(f"results/logs/{row['run_name']}.console")
            if console.exists() or Path(row["log"]).exists() or Path(row["checkpoint"]).exists():
                raise RuntimeError(
                    f"Incomplete evidence for {row['run_name']}; preserve and inspect it"
                )
            cmd = [
                "uv",
                "run",
                "python",
                "-u",
                "scripts/train_shadow.py",
                "--model",
                row["model"],
                "--task",
                "BlockRotateZ",
                "--reward",
                "sparse",
                "--obs-regime",
                "shared",
                "--fixed-budget",
                "--seed",
                "42",
                "--steps",
                "1000000",
                "--device",
                args.device,
                "--run-name",
                row["run_name"],
            ]
            if row["distill"]:
                cmd += [
                    "--teacher-ckpt",
                    TEACHER,
                    "--distill-coef",
                    "0.1",
                    "--distill-end-steps",
                    "500000",
                ]
            if row["msg_spectral_norm"]:
                cmd += ["--msg-spectral-norm"]
            row.update(status="training", command=cmd)
            save(doc)
            print("Starting", row["run_name"], flush=True)
            with console.open("x") as output:
                subprocess.run(
                    cmd,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    check=True,
                    pass_fds=(lock_fd,),
                    env=os.environ.copy(),
                )
            if not reconcile(row):
                raise RuntimeError("Training did not reach its fixed budget")
        save(doc)
        print("Frozen evaluation:", row["run_name"], flush=True)
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "scripts/evaluate_theory_guided.py",
                "--run-name",
                row["run_name"],
            ],
            check=True,
            pass_fds=(lock_fd,),
        )
        row["status"] = "evaluated"
        save(doc)
    doc["complete"] = True
    save(doc)
    print("All four T2 cells trained and evaluated. T3 remains unauthorized.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        drive(args, lock.fileno())


if __name__ == "__main__":
    main()
