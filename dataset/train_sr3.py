# MSML 612 - Steps 3 and 4
# Train the SR3 diffusion model on the fixed train split in split.json.
# Each batch is (lr 64x64, bicubic condition 256x256, sharp target 256x256, class index).
# Training crops are flipped and rotated by 90 degrees with the condition and target
# together. Validation crops are not augmented.
# Saves the lowest validation loss to checkpoints/sr3_best.pt, the latest epoch to
# checkpoints/sr3_last.pt, and the per-epoch losses to results/step3/sr3_training_history.json.
# --resume continues the epoch count from a checkpoint. --epochs is the total epoch to reach.
# Use --no-class to train the model without the land-use embedding (Step 6).
import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from srcnn import ROOT
from sr3 import SR3
from ucmerced_sr3 import UCMercedTriples

parser = argparse.ArgumentParser()
parser.add_argument("--split", type=Path, default=ROOT / "split.json")
parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "sr3_best.pt")
parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "step3")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--learning-rate", type=float, default=2e-4)
parser.add_argument("--steps", type=int, default=200)  # number of noise steps
parser.add_argument("--base", type=int, default=32)  # UNet width
parser.add_argument("--crop", type=int, default=64)  # training crop size in pixels
parser.add_argument("--no-class", action="store_true")  # turn the class embedding off
parser.add_argument("--seed", type=int, default=612)
parser.add_argument("--device", default=None)
parser.add_argument("--resume", type=Path, default=None, help="checkpoint to continue from")
parser.add_argument("--ema-decay", type=float, default=None, help="enable EMA with decay in [0, 1)")
args = parser.parse_args()

if args.ema_decay is not None and not 0 <= args.ema_decay < 1:
    parser.error("--ema-decay must be in [0, 1)")


def crop_pair(cond, target, crop):
    """Crop the bicubic condition and the sharp target with the same window.

    Validation loss has to use this training crop. A full 256 frame is a
    different quantity and cannot be compared with the training loss.
    """
    top = random.randint(0, cond.shape[-2] - crop)
    left = random.randint(0, cond.shape[-1] - crop)
    window = (slice(None), slice(None), slice(top, top + crop), slice(left, left + crop))
    return cond[window], target[window]


def augment_pair(cond, target):
    """Flip and rotate the condition and the target by the same amount."""
    if random.random() < 0.5:
        cond = torch.flip(cond, [-1])
        target = torch.flip(target, [-1])
    turns = random.randint(0, 3)
    if turns:
        cond = torch.rot90(cond, turns, [-2, -1])
        target = torch.rot90(target, turns, [-2, -1])
    return cond, target


random.seed(args.seed)
torch.manual_seed(args.seed)
device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

train_data = UCMercedTriples(args.split, "train")
val_data = UCMercedTriples(args.split, "val")
train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=args.batch_size)

use_class = not args.no_class
num_classes = len(train_data.class_names)  # 21 for UC Merced
model = SR3(args.steps, args.base, num_classes, use_class).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
args.results_dir.mkdir(parents=True, exist_ok=True)
history_path = args.results_dir / "sr3_training_history.json"
last_path = args.checkpoint.with_name("sr3_last.pt")
best_val = float("inf")
history = []
start_epoch = 0
resume_from = None
if args.resume:
    resume_from = torch.load(args.resume, map_location=device)
    if bool(resume_from["use_class"]) != use_class or int(resume_from["crop"]) != args.crop:
        raise SystemExit("resume checkpoint does not match --no-class or --crop")
    model.load_state_dict(resume_from["model_state_dict"])
    start_epoch = int(resume_from["epoch"])
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        history = [row for row in history if row["epoch"] <= start_epoch]
    if history:
        best_val = min(row["val_loss"] for row in history)
    print(f"Resumed from {args.resume} at epoch {start_epoch}")
ema_model = None
if resume_from is not None and "ema_state_dict" in resume_from:
    if args.ema_decay is None:
        raise SystemExit("checkpoint contains EMA weights; pass --ema-decay to continue tracking them")
    if resume_from["ema_decay"] != args.ema_decay:
        raise SystemExit("resume checkpoint EMA decay does not match --ema-decay")
if args.ema_decay is not None:
    ema_model = copy.deepcopy(model).requires_grad_(False)
    if resume_from is not None and "ema_state_dict" in resume_from:
        ema_model.load_state_dict(resume_from["ema_state_dict"])
        print(f"Restored EMA weights (decay {args.ema_decay})")
    else:
        print(f"Initialized EMA from model weights (decay {args.ema_decay})")
if start_epoch >= args.epochs:
    raise SystemExit(
        f"checkpoint is already at epoch {start_epoch}; "
        "pass a larger --epochs to continue"
    )
print(
    f"Device: {device}; train: {len(train_data)}; val: {len(val_data)}; "
    f"class embedding: {use_class}; crop: {args.crop}"
)

for epoch in range(start_epoch + 1, args.epochs + 1):
    model.train()
    train_sum = 0.0
    for lr_img, cond, target, label in train_loader:
        # same random crop from the bicubic and sharp images (much faster than 256x256)
        cond, target = crop_pair(cond, target, args.crop)
        cond, target = augment_pair(cond, target)
        # rescale pixel values from [0, 1] to [-1, 1] for diffusion
        cond = cond.to(device) * 2 - 1
        target = target.to(device) * 2 - 1
        label = label.to(device)
        optimizer.zero_grad()
        loss = model.loss(cond, target, label)
        loss.backward()
        optimizer.step()
        if ema_model is not None and args.ema_decay is not None:
            with torch.no_grad():
                for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                    ema_param.lerp_(param, 1 - args.ema_decay)
        train_sum += loss.item() * cond.size(0)

    model.eval()
    val_sum = 0.0
    with torch.no_grad():
        for lr_img, cond, target, label in val_loader:
            cond, target = crop_pair(cond, target, args.crop)
            cond = cond.to(device) * 2 - 1
            target = target.to(device) * 2 - 1
            label = label.to(device)
            val_sum += model.loss(cond, target, label).item() * cond.size(0)

    train_loss = train_sum / len(train_data)
    val_loss = val_sum / len(val_data)
    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    print(f"Epoch {epoch:03d}/{args.epochs}: train loss={train_loss:.5f}, val loss={val_loss:.5f}")

    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "crop": args.crop,
        "use_class": use_class,
        "num_classes": num_classes,
        "steps": args.steps,
        "base": args.base,
        "seed": args.seed,
    }
    if ema_model is not None:
        payload["ema_state_dict"] = ema_model.state_dict()
        payload["ema_decay"] = args.ema_decay
    if val_loss < best_val:
        best_val = val_loss
        torch.save(payload, args.checkpoint)
        print(f"Saved best checkpoint: {args.checkpoint}")
    torch.save(payload, last_path)
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
