# MSML 612
# Author: Taner Bulbul
# AI usage: Used GitHub Copilot to help with Python syntax and graphs.
"""Evaluate bicubic upscaling or a trained SRCNN on UC Merced data.

Both methods use the selected paths in ``split.json`` and compare their
256x256 RGB predictions with the corresponding original high-resolution
images. Bicubic evaluation downsamples each image to 64x64 and resizes it back
to 256x256. SRCNN evaluation uses that bicubic-resized image as input to the
saved best checkpoint.

The script reports mean and standard deviation for per-image PSNR and SSIM,
and optionally AlexNet LPIPS,
and writes a JSON summary plus a per-image CSV under ``results/step2/``.
Example commands, run from this directory::

    python evaluate_bicubic_srcnn.py --method bicubic
    python evaluate_bicubic_srcnn.py --method srcnn
"""

import argparse
import csv
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import torch

from metrics import LPIPSMetric, image_metrics, summarize_metrics
from srcnn import (
    ROOT,
    SRCNN,
    image_to_tensor,
    load_rgb_image,
    load_split,
    make_bicubic_pair,
)


DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "srcnn_best.pt"
DEFAULT_RESULTS_DIR = ROOT / "results" / "step2"


def tensor_to_image(tensor):
    return tensor.permute(1, 2, 0).cpu().numpy()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def evaluate(args):
    split, images_dir = load_split(args.split)
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"UC Merced images not found at {images_dir}. "
            "Run prepare_ucmerced.py first."
        )
    paths = split[args.split_name]
    missing = [path for path in paths if not (images_dir / path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} {args.split_name} image(s) are missing under {images_dir}: "
            f"{', '.join(missing[:3])}"
        )

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    lpips_metric = LPIPSMetric(device) if args.lpips else None
    model = None
    if args.method == "srcnn":
        if not args.checkpoint.is_file():
            raise FileNotFoundError(
                f"SRCNN checkpoint not found: {args.checkpoint}. "
                "Train it first with train_srcnn.py."
            )
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model = SRCNN().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

    rows = []
    for relative_path in paths:
        target = load_rgb_image(images_dir / relative_path)
        _, condition = make_bicubic_pair(target)
        if model is None:
            prediction = condition
        else:
            condition_tensor = image_to_tensor(condition).unsqueeze(0).to(device)
            with torch.no_grad():
                prediction_tensor = model(condition_tensor).squeeze(0)
            prediction = np.clip(tensor_to_image(prediction_tensor), 0.0, 1.0)

        target_array = np.asarray(target, dtype=np.float32) / 255.0
        prediction_array = (
            np.asarray(prediction, dtype=np.float32) / 255.0
            if model is None
            else prediction
        )
        row = {"image": relative_path, **image_metrics(target_array, prediction_array)}
        if lpips_metric is not None:
            row["lpips"] = lpips_metric(target_array, prediction_array)
        rows.append(row)

    metric_names = ("psnr", "ssim", "lpips") if args.lpips else ("psnr", "ssim")
    summary = summarize_metrics(rows, metric_names)
    versions = {
        "python": platform.python_version(),
        "numpy": package_version("numpy"),
        "pillow": package_version("Pillow"),
        "scikit_image": package_version("scikit-image"),
        "torch": package_version("torch"),
    }
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_label = "validation" if args.split_name == "val" else "test"
    metrics_path = output_dir / f"{args.method}_{split_label}_metrics.json"
    csv_path = output_dir / f"{args.method}_{split_label}_per_image.csv"
    payload = {
        "method": args.method,
        "split": args.split_name,
        "split_file": str(args.split.resolve()),
        "image_count": len(rows),
        "resize": "Pillow bicubic: 256x256 -> 64x64 -> 256x256",
        "image_range": "[0, 1]",
        "metrics": summary,
        "versions": versions,
    }
    if args.method == "srcnn":
        payload["checkpoint"] = str(args.checkpoint.resolve())
    if args.lpips:
        payload["lpips_network"] = "alex"
        payload["versions"]["lpips"] = package_version("lpips")

    metrics_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", *metric_names))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{args.method} {split_label} metrics ({len(rows)} images)")
    print(
        f"PSNR: {summary['psnr']['mean']:.4f} +/- "
        f"{summary['psnr']['std']:.4f} dB"
    )
    print(
        f"SSIM: {summary['ssim']['mean']:.6f} +/- "
        f"{summary['ssim']['std']:.6f}"
    )
    if args.lpips:
        print(f"LPIPS: {summary['lpips']['mean']:.6f} +/- {summary['lpips']['std']:.6f}")
    print(f"Summary: {metrics_path}")
    print(f"Per-image scores: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("bicubic", "srcnn"), required=True)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--split-name", choices=("val", "test"), default="val")
    parser.add_argument("--lpips", action="store_true", help="also calculate AlexNet LPIPS")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", default=None, help="For example: cpu or cuda")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
