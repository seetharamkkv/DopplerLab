"""Run and log drift-reduction ablations.

This is intentionally small: it wraps the existing kinematics.run CLI, captures
stdout/stderr, writes JSONL records, and evaluates the best checkpoint.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def run_logged(command, cwd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("w") as log:
        log.write("$ " + " ".join(shlex.quote(str(x)) for x in command) + "\n\n")
        log.flush()
        completed = subprocess.run(command, cwd=cwd, text=True, stdout=log, stderr=subprocess.STDOUT)
    return dict(returncode=completed.returncode, seconds=time.time() - started)


def load_metrics(path):
    with Path(path).open() as f:
        return json.load(f)["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--selection", choices=("velocity", "fde", "direct_fde", "direct_ade", "direct_combo", "drift"),
                        default="fde")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--loss-weight", action="append", default=[])
    parser.add_argument("--manifest", type=Path, default=Path("runs/drift_ablation_manifest.jsonl"))
    parser.add_argument("--log-dir", type=Path, default=Path("runs/drift_ablation_logs"))
    args = parser.parse_args()

    cwd = Path.cwd()
    record = dict(name=args.name, output=str(args.output), resume=str(args.resume),
                  data=str(args.data), epochs=args.epochs, selection=args.selection,
                  lr=args.lr, accumulation=args.accumulation,
                  loss_weight=list(args.loss_weight), status="started",
                  started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    append_jsonl(args.manifest, record)

    train_cmd = [sys.executable, "-m", "kinematics.run", "train", "--data", str(args.data),
                 "--resume", str(args.resume), "--output", str(args.output),
                 "--epochs", str(args.epochs), "--selection", args.selection,
                 "--lr", str(args.lr), "--accumulation", str(args.accumulation)]
    for item in args.loss_weight:
        train_cmd.extend(["--loss-weight", item])
    train_result = run_logged(train_cmd, cwd, args.log_dir / f"{args.name}_train.log")
    record.update(status="train_finished", train=train_result)
    append_jsonl(args.manifest, record)
    if train_result["returncode"] != 0:
        raise SystemExit(train_result["returncode"])

    metrics_path = args.output / "test_metrics.json"
    eval_cmd = [sys.executable, "-m", "kinematics.run", "evaluate", "--data", str(args.data),
                "--checkpoint", str(args.output / "best.pt"), "--partition", "test",
                "--output", str(metrics_path)]
    eval_result = run_logged(eval_cmd, cwd, args.log_dir / f"{args.name}_test.log")
    metrics = load_metrics(metrics_path) if metrics_path.is_file() else None
    record.update(status="complete" if eval_result["returncode"] == 0 else "eval_failed",
                  eval=eval_result, test_metrics=metrics)
    append_jsonl(args.manifest, record)
    raise SystemExit(eval_result["returncode"])


if __name__ == "__main__":
    main()
