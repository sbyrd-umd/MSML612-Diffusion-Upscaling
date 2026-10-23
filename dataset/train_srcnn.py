# MSML 612
# Author: Taner Bulbul
# AI usage: Used GitHub Copilot to help with Python syntax and graphs.
# 
# Caution: Training consumes significant GPU memory and time,
# especially with large batch sizes.
"""Train and select the SRCNN super-resolution baseline.

The script uses the fixed train and validation partitions in ``split.json``.
For every original 256x256 image, the data loader creates a bicubic
downsample-then-upsample input, while keeping the original image as the target.
SRCNN is optimized on training images with mean squared error and Adam; the
validation split is used only to measure quality and select the checkpoint
with the highest mean per-image PSNR.

Each epoch prints training loss and validation PSNR/SSIM statistics. The best
model weights and selection metadata are written to
``checkpoints/srcnn_best.pt`` by default. Per-epoch training and validation
metrics are written to ``results/step2/srcnn_training_history.json``. Defaults
are 50 epochs, batch size 8, learning rate 0.001, and seed 612; command-line
options can override these settings. Run ``python train_srcnn.py --help`` for
the complete list.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from metrics import image_metrics, summarize_metrics
from srcnn import ROOT, SRCNN, UCMercedPairs


DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "srcnn_best.pt"
DEFAULT_RESULTS_DIR = ROOT / "results" / "step2"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    model.eval()
    rows = []
    squared_error_sum = 0.0
    pixel_count = 0
    with torch.no_grad():
        for conditions, targets in loader:
            conditions = conditions.to(device)
            targets = targets.to(device)
            predictions = model(conditions)
            squared_error_sum += nn.functional.mse_loss(
                predictions, targets, reduction="sum"
            ).item()
            pixel_count += targets.numel()

            for target, prediction in zip(targets, predictions):
                target_array = target.permute(1, 2, 0).cpu().numpy()
                prediction_array = prediction.permute(1, 2, 0).cpu().numpy()
                rows.append(image_metrics(target_array, prediction_array))

    return {
        "mse": squared_error_sum / pixel_count,
        **summarize_metrics(rows),
    }


def train(args):
    seed_everything(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_dataset = UCMercedPairs(args.split, "train")
    val_dataset = UCMercedPairs(args.split, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = SRCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()
    checkpoint_path = Path(args.checkpoint)
    history_path = Path(args.results_dir) / "srcnn_training_history.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    best_psnr = float("-inf")
    history = []
    print(
        f"Device: {device}; training images: {len(train_dataset)}; "
        f"validation images: {len(val_dataset)}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        image_count = 0
        for conditions, targets in train_loader:
            conditions = conditions.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(conditions), targets)
            loss.backward()
            optimizer.step()
            batch_count = conditions.size(0)
            train_loss_sum += loss.item() * batch_count
            image_count += batch_count

        val_metrics = evaluate(model, val_loader, device)
        epoch_result = {
            "epoch": epoch,
            "train_mse": train_loss_sum / image_count,
            "validation_mse": val_metrics["mse"],
            "validation_psnr_mean": val_metrics["psnr"]["mean"],
            "validation_psnr_std": val_metrics["psnr"]["std"],
            "validation_ssim_mean": val_metrics["ssim"]["mean"],
            "validation_ssim_std": val_metrics["ssim"]["std"],
        }
        history.append(epoch_result)
        print(
            f"Epoch {epoch:03d}/{args.epochs}: "
            f"train MSE={epoch_result['train_mse']:.6f}, "
            f"val PSNR={epoch_result['validation_psnr_mean']:.3f} "
            f"+/- {epoch_result['validation_psnr_std']:.3f} dB, "
            f"val SSIM={epoch_result['validation_ssim_mean']:.5f}"
        )

        if epoch_result["validation_psnr_mean"] > best_psnr:
            best_psnr = epoch_result["validation_psnr_mean"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_psnr_mean": best_psnr,
                    "architecture": "SRCNN RGB 9-1-5, channels 64-32",
                    "split_path": str(Path(args.split).resolve()),
                    "seed": args.seed,
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint: {checkpoint_path}")

        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(f"Training history: {history_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=612)
    parser.add_argument("--device", default=None, help="For example: cpu or cuda")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    return args


if __name__ == "__main__":
    train(parse_args())
