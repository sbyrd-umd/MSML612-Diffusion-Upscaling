"""Compare SR3 DDIM sampling steps using the existing evaluation pipeline."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--split-name", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "sr3_best.pt")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "sr3_sampling")
    parser.add_argument("--ddim-steps", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--use-ema", action="store_true", help="evaluate EMA weights stored in the checkpoint")
    parser.add_argument("--lpips", action="store_true", help="also calculate AlexNet LPIPS")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=16)
    parser.add_argument("--one-per-class", action="store_true")
    parser.add_argument("--seed", type=int, default=612)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if any(steps < 1 for steps in args.ddim_steps):
        parser.error("--ddim-steps values must be positive")
    if len(set(args.ddim_steps)) != len(args.ddim_steps):
        parser.error("--ddim-steps values must be unique")
    if args.batch_size < 1 or args.save_every < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size, --save-every and --limit must be positive")
    if args.one_per_class and args.limit is not None:
        parser.error("--limit cannot be combined with --one-per-class")

    import torch

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if args.use_ema and "ema_state_dict" not in checkpoint:
        parser.error(f"checkpoint {args.checkpoint} does not contain EMA weights")
    training_steps = int(checkpoint["steps"])
    if any(steps > training_steps for steps in args.ddim_steps):
        parser.error(f"--ddim-steps cannot exceed the checkpoint's {training_steps} diffusion steps")
    del checkpoint

    summaries = []
    for steps in args.ddim_steps:
        results_dir = args.results_dir / f"ddim_{steps}"
        command = [
            sys.executable, str(ROOT / "evaluate_sr3.py"),
            "--split", str(args.split),
            "--split-name", args.split_name,
            "--checkpoint", str(args.checkpoint),
            "--results-dir", str(results_dir),
            "--ddim-steps", str(steps),
            "--batch-size", str(args.batch_size),
            "--save-every", str(args.save_every),
            "--seed", str(args.seed),
        ]
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        if args.one_per_class:
            command.append("--one-per-class")
        if args.use_ema:
            command.append("--use-ema")
        if args.lpips:
            command.append("--lpips")
        if args.device is not None:
            command.extend(["--device", args.device])

        print(f"\nEvaluating {steps} DDIM steps", flush=True)
        subprocess.run(command, check=True)
        metrics_path = results_dir / f"sr3_{args.split_name}_metrics.json"
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        for metric in (("psnr", "ssim", "lpips") if args.lpips else ("psnr", "ssim")):
            if math.isnan(summary["metrics"][metric]["mean"]):
                raise ValueError(f"{metrics_path} contains a NaN mean {metric.upper()} score")
        summaries.append(summary)

    summary_path = args.results_dir / f"sampling_comparison_{args.split_name}.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print("\nDDIM steps  Images  PSNR (dB)  SSIM" + ("     LPIPS" if args.lpips else ""))
    for summary in summaries:
        line = (
            f"{summary['sampling_steps']:10d}  {summary['image_count']:6d}  "
            f"{summary['metrics']['psnr']['mean']:9.4f}  {summary['metrics']['ssim']['mean']:.6f}"
        )
        if args.lpips:
            line += f"  {summary['metrics']['lpips']['mean']:.6f}"
        print(line)
    print(f"Sampling comparison: {summary_path}")


if __name__ == "__main__":
    main()
