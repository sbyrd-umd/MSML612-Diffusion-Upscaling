"""Rerun the Phase 1 test scores and check them against the tracked JSON.

The default command does not train. It needs the three weight files in
checkpoints/, then scores bicubic, SRCNN, and both SR3 checkpoints, trains
both land-use probes, and compares the new numbers with the JSON already in
results/step6/. The comparison is loaded before anything is overwritten.

From this directory:

    python reproduce_phase1.py

A from-scratch rerun trains SRCNN and both residual SR3 models first. The
reported SR3 checkpoints were trained on a laptop NVIDIA GeForce RTX 4060.
That path is long and still has to match the tracked test scores:

    python reproduce_phase1.py --train
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from srcnn import ROOT

RESULTS = ROOT / "results" / "step6"
CHECKPOINTS = ROOT / "checkpoints"
WEIGHTS = (
    CHECKPOINTS / "srcnn_best.pt",
    CHECKPOINTS / "sr3_residual.pt",
    CHECKPOINTS / "sr3_residual_noclass.pt",
)
METRIC_FILES = (
    "bicubic_test_metrics.json",
    "srcnn_test_metrics.json",
    "sr3_test_metrics.json",
    "sr3_noclass_test_metrics.json",
)
CLASSIFIER_FILES = (
    "classifier_test.json",
    "resnet18_test.json",
)
METRIC_NAMES = ("psnr", "ssim", "lpips")
# A smaller gap is treated as the same number. A real change in the table fails.
TOLERANCE = 1e-4


def run(script, extra):
    command = [sys.executable, script, *extra]
    print("+ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise SystemExit(f"{script} exited {completed.returncode}")


def display(path):
    candidate = path if path.is_absolute() else ROOT / path
    try:
        return candidate.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def require_weights():
    missing = [path for path in WEIGHTS if not path.is_file()]
    if not missing:
        return
    print("The Phase 1 weight files are not in git. Copy each missing file to this path:", flush=True)
    for path in missing:
        print(f"  {display(path)}", flush=True)
    raise SystemExit(1)


def load_reference():
    """Read the tracked scores before a later command replaces those files."""
    reference = {}
    missing = []
    for name in METRIC_FILES + CLASSIFIER_FILES:
        path = RESULTS / name
        if not path.is_file():
            missing.append(name)
            continue
        reference[name] = json.loads(path.read_text(encoding="utf-8"))
    if missing:
        print("Tracked result files are missing from results/step6/:", flush=True)
        for name in missing:
            print(f"  {name}", flush=True)
        raise SystemExit(1)
    return reference


def metric_failures(name, before, after):
    failures = []
    for metric in METRIC_NAMES:
        old = before["metrics"][metric]["mean"]
        new = after["metrics"][metric]["mean"]
        if abs(old - new) > TOLERANCE:
            failures.append(f"{name} {metric} mean: tracked {old:.6f}, new {new:.6f}")
    if before.get("image_count") != after.get("image_count"):
        failures.append(
            f"{name} image count: tracked {before.get('image_count')}, new {after.get('image_count')}"
        )
    return failures


def count_failures(name, before, after):
    failures = []
    old_scores = before["accuracies"]
    new_scores = after["accuracies"]
    for key in old_scores:
        if key not in new_scores:
            failures.append(f"{name} is missing the {key} count")
            continue
        old = old_scores[key]["correct"]
        new = new_scores[key]["correct"]
        if old != new:
            failures.append(f"{name} {key}: tracked {old} correct, new {new} correct")
    return failures


def compare(reference):
    failures = []
    for name in METRIC_FILES:
        after = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        failures.extend(metric_failures(name, reference[name], after))
    for name in CLASSIFIER_FILES:
        after = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        failures.extend(count_failures(name, reference[name], after))
    if failures:
        print("The new run does not match the tracked Phase 1 results:", flush=True)
        for line in failures:
            print(f"  {line}", flush=True)
        raise SystemExit(1)
    print("Phase 1 check passed. The new means and classifier counts match the tracked JSON.", flush=True)


def score(device):
    device_arg = ["--device", device] if device else []
    run(
        "evaluate_bicubic_srcnn.py",
        ["--method", "bicubic", "--crop", "128", "--split-name", "test", *device_arg],
    )
    run(
        "evaluate_bicubic_srcnn.py",
        ["--method", "srcnn", "--crop", "128", "--split-name", "test", *device_arg],
    )
    run(
        "evaluate_sr3.py",
        [
            "--split-name", "test",
            "--checkpoint", "checkpoints/sr3_residual.pt",
            "--results-dir", "results/step6",
            "--name", "sr3",
            "--ddim-steps", "50",
            *device_arg,
        ],
    )
    run(
        "evaluate_sr3.py",
        [
            "--split-name", "test",
            "--checkpoint", "checkpoints/sr3_residual_noclass.pt",
            "--results-dir", "results/step6",
            "--name", "sr3_noclass",
            "--ddim-steps", "50",
            *device_arg,
        ],
    )
    run("step6_report.py", device_arg)
    run("train_landuse_classifier.py", device_arg)
    run("evaluate_landuse_classifier.py", device_arg)


def train(device):
    device_arg = ["--device", device] if device else []
    run("prepare_ucmerced.py", [])
    run("train_srcnn.py", device_arg)
    run(
        "train_sr3.py",
        [
            "--residual", "--crop", "128", "--epochs", "20",
            "--checkpoint", "checkpoints/sr3_residual.pt",
            "--results-dir", "results/residual",
            *device_arg,
        ],
    )
    run(
        "train_sr3.py",
        [
            "--residual", "--no-class", "--crop", "128", "--base", "64", "--epochs", "20",
            "--checkpoint", "checkpoints/sr3_residual_noclass.pt",
            "--results-dir", "results/residual-noclass",
            *device_arg,
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train SRCNN and both residual SR3 models before scoring. This is the long path.",
    )
    parser.add_argument("--device", default=None, help="For example: cpu or cuda")
    args = parser.parse_args()

    reference = load_reference()
    if args.train:
        print(
            "Training from scratch. The reported SR3 checkpoints were trained on a laptop RTX 4060.",
            flush=True,
        )
        train(args.device)
    require_weights()
    score(args.device)
    compare(reference)


if __name__ == "__main__":
    main()
