"""Write a diagnostic report even when torch/NeMo imports fail.

python -m kinematics.diagnose --data /path/to/5k_dataset --output diagnosis.json
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback


def worker(task, data, device, result):
    try:
        from .checks import analytical_checks, loss_checks, nemo_checks, dataset_checks
        functions = {"analytical": analytical_checks, "loss": loss_checks,
                     "dataset": lambda: dataset_checks(data), "nemo": lambda: nemo_checks(device, data)}
        report = functions[task]()
    except Exception:
        report = dict(status="failed", traceback=traceback.format_exc())
    Path(result).write_text(json.dumps(report, indent=2)+"\n")
    return 0 if report["status"] in ("passed", "skipped") else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("diagnosis.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--worker", choices=("analytical", "loss", "dataset", "nemo"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(worker(args.worker, args.data, args.device, args.output))
    packages = {}
    for package in ("torch", "nemo_toolkit", "numpy", "scipy", "torchaudio", "lightning", "transformers"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "missing"
    report = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                  packages=packages, device=args.device, stages={})
    with tempfile.TemporaryDirectory() as temp:
        for task in ("analytical", "loss", "dataset", "nemo"):
            result = Path(temp)/(task+".json")
            command = [sys.executable, "-m", "kinematics.diagnose", "--worker", task,
                       "--output", str(result), "--device", args.device]
            if args.data:
                command.extend(["--data", str(args.data.expanduser().resolve())])
            started = time.monotonic()
            try:
                completed = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, timeout=args.timeout)
                stage = json.loads(result.read_text()) if result.is_file() else dict(
                    status="failed", reason="Worker exited without a result")
                stage.update(returncode=completed.returncode, stdout=completed.stdout[-20000:],
                             stderr=completed.stderr[-20000:])
            except subprocess.TimeoutExpired as error:
                stage = dict(status="failed", reason=f"Timeout after {args.timeout}s",
                             stdout=str(error.stdout)[-20000:], stderr=str(error.stderr)[-20000:])
            stage["seconds"] = time.monotonic()-started
            report["stages"][task] = stage
            print(f"{task}: {stage['status']}", flush=True)
    report["passed"] = all(x["status"] in ("passed", "skipped") for x in report["stages"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(f"Report saved to {args.output.resolve()}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
