# MSML 612
# Author: Taner Bulbul
# AI usage: Used GitHub Copilot to help with Python syntax and graphs.

"""Create comparison and training-curve plots from Step 2 result files.

The script reads per-image PSNR/SSIM CSV files produced by
``evaluate_bicubic_srcnn.py`` for bicubic and SRCNN, plus the per-epoch JSON
history produced by ``train_srcnn.py``. It verifies that both methods scored
the same validation image set before creating a side-by-side box plot of
their metric distributions. A second figure shows the mean validation PSNR
and SSIM over training epochs, with bands for one standard deviation across
validation images.

By default, inputs and output PNGs are in ``results/step2/``. Generate them
after bicubic evaluation, SRCNN training, and SRCNN evaluation have completed::

    python plot_step2_results.py

Use ``--results-dir`` to read and write results in another directory.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from srcnn import ROOT


DEFAULT_RESULTS_DIR = ROOT / "results" / "step2"


def read_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required validation metrics file not found: {path}. "
            "Run evaluate_bicubic_srcnn.py for both bicubic and SRCNN first."
        )

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Validation metrics file is empty: {path}")

    metrics = {}
    for row in rows:
        image = row.get("image")
        if not image:
            raise ValueError(f"Missing 'image' value in {path}")
        try:
            metrics[image] = {
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid metric row in {path}: {row}") from error
    return metrics


def read_history(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"SRCNN training history not found: {path}. "
            "Run train_srcnn.py first."
        )

    with path.open(encoding="utf-8") as handle:
        history = json.load(handle)
    if not isinstance(history, list) or not history:
        raise ValueError(f"Training history is empty or invalid: {path}")
    required = (
        "epoch",
        "validation_psnr_mean",
        "validation_psnr_std",
        "validation_ssim_mean",
        "validation_ssim_std",
    )
    for row in history:
        if any(key not in row for key in required):
            raise ValueError(f"Training history row is missing values: {row}")
    return history


def plot_validation_comparison(bicubic, srcnn, output_path):
    images = sorted(set(bicubic) & set(srcnn))
    if not images:
        raise ValueError("Bicubic and SRCNN result files have no images in common")
    if set(bicubic) != set(srcnn):
        raise ValueError(
            "Bicubic and SRCNN validation files contain different image sets"
        )

    methods = ("Bicubic", "SRCNN")
    colors = ("#4C78A8", "#F58518")
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, metric, title, ylabel in (
        (axes[0], "psnr", "PSNR by validation image", "PSNR (dB)"),
        (axes[1], "ssim", "SSIM by validation image", "SSIM"),
    ):
        values = [
            [results[image][metric] for image in images]
            for results in (bicubic, srcnn)
        ]
        box = axis.boxplot(
            values,
            tick_labels=methods,
            patch_artist=True,
            showmeans=True,
        )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)

    figure.suptitle(f"UC Merced validation comparison ({len(images)} images)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_training_history(history, output_path):
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric, std_key, title, ylabel in (
        (
            axes[0],
            "validation_psnr_mean",
            "validation_psnr_std",
            "Validation PSNR",
            "PSNR (dB)",
        ),
        (
            axes[1],
            "validation_ssim_mean",
            "validation_ssim_std",
            "Validation SSIM",
            "SSIM",
        ),
    ):
        means = np.asarray([row[metric] for row in history], dtype=float)
        stds = np.asarray([row[std_key] for row in history], dtype=float)
        axis.plot(epochs, means, color="#F58518", marker="o", markersize=3)
        axis.fill_between(
            epochs,
            means - stds,
            means + stds,
            color="#F58518",
            alpha=0.18,
            label="± 1 standard deviation across images",
        )
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")

    figure.suptitle("SRCNN validation metrics during training")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Folder containing validation CSVs and training history",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    bicubic_path = args.results_dir / "bicubic_validation_per_image.csv"
    srcnn_path = args.results_dir / "srcnn_validation_per_image.csv"
    history_path = args.results_dir / "srcnn_training_history.json"
    comparison_path = args.results_dir / "validation_metric_comparison.png"
    history_plot_path = args.results_dir / "srcnn_training_curves.png"

    bicubic = read_metrics(bicubic_path)
    srcnn = read_metrics(srcnn_path)
    history = read_history(history_path)
    plot_validation_comparison(bicubic, srcnn, comparison_path)
    plot_training_history(history, history_plot_path)
    print(f"Saved validation comparison graph: {comparison_path}")
    print(f"Saved SRCNN training graph: {history_plot_path}")


if __name__ == "__main__":
    main()
