# MSML 612
# Author: Taner Bulbul
# AI usage: Used GitHub Copilot to help with Python syntax and graphs.
"""Evaluate bicubic upscaling or a trained SRCNN on UC Merced validation data.

Both methods use the validation paths in ``split.json`` and compare their
256x256 RGB predictions with the corresponding original high-resolution
images. Bicubic evaluation downsamples each image to 64x64 and resizes it back
to 256x256. SRCNN evaluation uses that bicubic-resized image as input to the
saved best checkpoint.

The script reports mean and standard deviation for per-image PSNR and SSIM,
and writes a JSON summary plus a per-image CSV under ``results/step2/``.

``--crop`` center-crops the prediction and the target before scoring. The
default, 256, scores the full frame, so the published bicubic and SRCNN
numbers stay the comparison. SRCNN still runs on the full frame; the crop
is applied to its output and the target so the pixels match. Use that when
an SR3 retrain was scored on a 128 crop.

Example commands, run from this directory::

    python evaluate_bicubic_srcnn.py --method bicubic
    python evaluate_bicubic_srcnn.py --method srcnn
    python evaluate_bicubic_srcnn.py --method bicubic --crop 128
    python evaluate_bicubic_srcnn.py --method srcnn --crop 128
"""

import argparse
import csv
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import torch

from metrics import image_metrics, summarize_metrics
from srcnn import (
    IMAGE_SIZE,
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


def center_crop_hwc(image, crop):
    """Center-crop an HxWxC array. A crop that covers the frame is a no-op."""
    height, width = image.shape[:2]
    if crop >= height and crop >= width:
        return image
    top = (height - crop) // 2
    left = (width - crop) // 2
    return image[top:top + crop, left:left + crop]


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
    paths = split["val"]
    missing = [path for path in paths if not (images_dir / path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} validation image(s) are missing under {images_dir}: "
            f"{', '.join(missing[:3])}"
        )

    if args.crop < 1 or args.crop > IMAGE_SIZE:
        raise SystemExit(f"--crop must be between 1 and {IMAGE_SIZE}")
    score_size = args.crop if args.crop < IMAGE_SIZE else IMAGE_SIZE
    if args.crop < IMAGE_SIZE:
        print(f"Center-cropping the prediction and the target to {args.crop}.")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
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
        # SRCNN (and bicubic) still see the full frame. The crop is applied
        # to the output and the target so both methods are scored on the same pixels.
        target_array = center_crop_hwc(target_array, args.crop)
        prediction_array = center_crop_hwc(prediction_array, args.crop)
        rows.append(
            {
                "image": relative_path,
                **image_metrics(target_array, prediction_array),
            }
        )

    summary = summarize_metrics(rows)
    versions = {
        "python": platform.python_version(),
        "numpy": package_version("numpy"),
        "pillow": package_version("Pillow"),
        "scikit_image": package_version("scikit-image"),
        "torch": package_version("torch"),
    }
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{args.method}_validation_metrics.json"
    csv_path = output_dir / f"{args.method}_validation_per_image.csv"
    payload = {
        "method": args.method,
        "split": "val",
        "split_file": str(args.split.resolve()),
        "image_count": len(rows),
        "resize": "Pillow bicubic: 256x256 -> 64x64 -> 256x256",
        "image_range": "[0, 1]",
        "score_size": score_size,
        "metrics": summary,
        "versions": versions,
    }
    if args.method == "srcnn":
        payload["checkpoint"] = str(args.checkpoint.resolve())

    metrics_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "psnr", "ssim"))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{args.method} validation metrics ({len(rows)} images)")
    print(
        f"PSNR: {summary['psnr']['mean']:.4f} +/- "
        f"{summary['psnr']['std']:.4f} dB"
    )
    print(
        f"SSIM: {summary['ssim']['mean']:.6f} +/- "
        f"{summary['ssim']['std']:.6f}"
    )
    print(f"Summary: {metrics_path}")
    print(f"Per-image scores: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("bicubic", "srcnn"), required=True)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", default=None, help="For example: cpu or cuda")
    parser.add_argument(
        "--crop",
        type=int,
        default=IMAGE_SIZE,
        help="Center-crop the prediction and the target to this size before scoring. "
        "256 scores the full frame. SRCNN still runs on the full frame.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
