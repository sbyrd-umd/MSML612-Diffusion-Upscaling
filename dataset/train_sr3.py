# MSML 612 - Retrain the class-conditioned SR3 model.
# Each batch is (lr 64x64, bicubic condition 256x256, sharp target 256x256, class index).
# A crop is applied only when --crop is below 256, and each training image gets its own window.
# Flips and 90 degree rotations are applied to the condition and the target together.
# Validation loss uses one center crop at the training size.
# After every optimizer step an EMA copy is updated (decay 0.999, with early-step warmup).
# Every 5 epochs that copy is sampled with 50-step DDIM on a fixed 8-image probe.
# --checkpoint keeps the EMA weights with the highest probe PSNR.
# The same stem with _last before the extension is the latest epoch, and the file to pass to --resume.
# The scored run is checkpoints/sr3_residual.pt under results/residual.
# --epochs is the total epoch to reach. --residual diffuses (target - condition) / 2.
import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from metrics import image_metrics
from srcnn import ROOT
from sr3 import SR3
from ucmerced_sr3 import UCMercedTriples

# First validation image of each of these classes. Re-seeded with 612 on every probe.
PROBE_CLASSES = (
    "beach",
    "forest",
    "harbor",
    "runway",
    "agricultural",
    "parkinglot",
    "storagetanks",
    "baseballdiamond",
)
PROBE_EVERY = 5
PROBE_DDIM_STEPS = 50
PROBE_SEED = 612
GRAD_CLIP = 1.0
EMA_DECAY = 0.999

parser = argparse.ArgumentParser()
parser.add_argument("--split", type=Path, default=ROOT / "split.json")
parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "sr3_retrain.pt")
parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "retrain")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--grad-accum", type=int, default=8)  # optimizer step every this many batches
parser.add_argument("--learning-rate", type=float, default=2e-4)
parser.add_argument("--steps", type=int, default=200)  # number of noise steps
parser.add_argument("--base", type=int, default=64)  # UNet width
parser.add_argument("--crop", type=int, default=256)  # training crop; 256 keeps the full frame
parser.add_argument("--residual", action="store_true")  # diffuse (target - condition) / 2
parser.add_argument("--no-class", action="store_true")  # turn the class embedding off
parser.add_argument("--seed", type=int, default=612)
parser.add_argument("--device", default=None)
parser.add_argument("--resume", type=Path, default=None, help="checkpoint to continue from")
args = parser.parse_args()


def crop_pair(cond, target, crop, center=False):
    """Crop the bicubic condition and the sharp target with the same window.

    Full frames (crop covering the image) are returned unchanged. Training
    draws a separate window for each image. Validation and the probe use the
    center window so those numbers are not a new random crop every time.
    """
    height, width = cond.shape[-2], cond.shape[-1]
    if crop >= height and crop >= width:
        return cond, target
    if center:
        top = (height - crop) // 2
        left = (width - crop) // 2
        window = (slice(None), slice(None), slice(top, top + crop), slice(left, left + crop))
        return cond[window], target[window]
    conds = []
    targets = []
    for one_cond, one_target in zip(cond, target):
        top = random.randint(0, height - crop)
        left = random.randint(0, width - crop)
        conds.append(one_cond[:, top:top + crop, left:left + crop])
        targets.append(one_target[:, top:top + crop, left:left + crop])
    return torch.stack(conds), torch.stack(targets)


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


def ema_rate(step, decay=EMA_DECAY):
    """Decay 0.999, pulled down on the first updates so EMA can leave initialization."""
    return min(decay, (1 + step) / (10 + step))


def update_ema(ema, model, step):
    rate = ema_rate(step)
    with torch.no_grad():
        for ema_param, param in zip(ema.parameters(), model.parameters()):
            ema_param.mul_(rate).add_(param, alpha=1.0 - rate)


def capture_rng():
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def probe_indices(dataset):
    found = {}
    for index, path in enumerate(dataset.paths):
        name = Path(path).parent.name
        if name in PROBE_CLASSES and name not in found:
            found[name] = index
    missing = [name for name in PROBE_CLASSES if name not in found]
    if missing:
        raise SystemExit("no validation image for: " + ", ".join(missing))
    return [(name, found[name]) for name in PROBE_CLASSES]


def save_strip(cond, prediction, target, path):
    """Save bicubic | sample | ground truth across the width. Tensors are CHW in [0, 1]."""
    strip = torch.cat([cond, prediction, target], dim=2)
    array = (strip.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    Image.fromarray(array).save(path)


def run_probe(ema, dataset, indices, crop, device, epoch, probes_dir):
    """50-step DDIM on the fixed probe. The RNG is reseeded, then put back."""
    rng_state = capture_rng()
    try:
        torch.manual_seed(PROBE_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(PROBE_SEED)
        ema.eval()
        epoch_dir = probes_dir / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        scores = []
        for class_name, index in indices:
            _lr_img, cond, target, label = dataset[index]
            cond, target = crop_pair(cond.unsqueeze(0), target.unsqueeze(0), crop, center=True)
            cond_m = cond.to(device) * 2 - 1
            label_m = label.view(1).to(device)
            pred = ((ema.sample(cond_m, label_m, PROBE_DDIM_STEPS).cpu() + 1) / 2).clamp(0, 1)
            target_cpu = target.cpu()
            scores.append(
                image_metrics(
                    target_cpu[0].permute(1, 2, 0).numpy(),
                    pred[0].permute(1, 2, 0).numpy(),
                )["psnr"]
            )
            save_strip(cond[0], pred[0], target_cpu[0], epoch_dir / f"{class_name}.png")
        return sum(scores) / len(scores)
    finally:
        restore_rng(rng_state)


def checkpoint_payload(model, ema, optimizer, epoch, train_loss, val_loss, probe_psnr, ema_updates):
    # model_state_dict is the EMA copy so a scorer can load this file directly.
    # online_state_dict is the training weights --resume has to continue from.
    return {
        "model_state_dict": ema.state_dict(),
        "online_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "probe_psnr": probe_psnr,
        "crop": args.crop,
        "use_class": not args.no_class,
        "num_classes": num_classes,
        "steps": args.steps,
        "base": args.base,
        "residual": bool(model.residual),
        "seed": args.seed,
        "ema_updates": ema_updates,
    }


def best_probe_psnr(history):
    scores = [row["probe_psnr"] for row in history if row.get("probe_psnr") is not None]
    return max(scores) if scores else float("-inf")


def refuse_resume(saved, use_class):
    required = ("use_class", "crop", "base", "residual")
    missing = [key for key in required if key not in saved]
    if missing:
        raise SystemExit("resume checkpoint is missing " + ", ".join(missing))
    mismatches = []
    if bool(saved["use_class"]) != use_class:
        mismatches.append("--no-class")
    if int(saved["crop"]) != args.crop:
        mismatches.append("--crop")
    if int(saved["base"]) != args.base:
        mismatches.append("--base")
    if bool(saved["residual"]) != bool(args.residual):
        mismatches.append("--residual")
    if mismatches:
        raise SystemExit("resume checkpoint does not match " + ", ".join(mismatches))


if args.grad_accum < 1:
    raise SystemExit("--grad-accum must be at least 1")
if args.crop < 8 or args.crop % 8 != 0 or args.crop > 256:
    raise SystemExit("--crop must be a multiple of 8 and at most 256")

random.seed(args.seed)
torch.manual_seed(args.seed)
device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

train_data = UCMercedTriples(args.split, "train")
val_data = UCMercedTriples(args.split, "val")
train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=args.batch_size)
probe_ids = probe_indices(val_data)

use_class = not args.no_class
num_classes = len(train_data.class_names)  # 21 for UC Merced
model = SR3(args.steps, args.base, num_classes, use_class, residual=args.residual).to(device)
ema = copy.deepcopy(model).eval()
ema.requires_grad_(False)
optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
args.results_dir.mkdir(parents=True, exist_ok=True)
history_path = args.results_dir / "sr3_training_history.json"
last_path = args.checkpoint.with_name(args.checkpoint.stem + "_last.pt")
probes_dir = args.results_dir / "probes"
history = []
start_epoch = 0
ema_updates = 0
if args.resume:
    resume_from = torch.load(args.resume, map_location=device)
    refuse_resume(resume_from, use_class)
    online = resume_from.get("online_state_dict", resume_from["model_state_dict"])
    model.load_state_dict(online)
    ema.load_state_dict(resume_from.get("ema_state_dict", resume_from["model_state_dict"]))
    if "optimizer_state_dict" in resume_from:
        optimizer.load_state_dict(resume_from["optimizer_state_dict"])
    start_epoch = int(resume_from["epoch"])
    ema_updates = int(resume_from.get("ema_updates", 0))
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        history = [row for row in history if row["epoch"] <= start_epoch]
    print(f"Resumed from {args.resume} at epoch {start_epoch}")
if start_epoch >= args.epochs:
    raise SystemExit(
        f"checkpoint is already at epoch {start_epoch}; "
        "pass a larger --epochs to continue"
    )
best_psnr = best_probe_psnr(history)
print(
    f"Device: {device}; train: {len(train_data)}; val: {len(val_data)}; "
    f"class embedding: {use_class}; crop: {args.crop}; base: {args.base}; "
    f"batch: {args.batch_size}; grad accum: {args.grad_accum}; "
    f"residual: {bool(model.residual)}"
)

for epoch in range(start_epoch + 1, args.epochs + 1):
    model.train()
    train_sum = 0.0
    pending = 0
    optimizer.zero_grad()
    batch_count = len(train_loader)
    for batch_index, (_lr_img, cond, target, label) in enumerate(train_loader, start=1):
        cond, target = crop_pair(cond, target, args.crop)
        cond, target = augment_pair(cond, target)
        # rescale pixel values from [0, 1] to [-1, 1] for diffusion
        cond = cond.to(device) * 2 - 1
        target = target.to(device) * 2 - 1
        label = label.to(device)
        loss = model.loss(cond, target, label)
        (loss / args.grad_accum).backward()
        pending += 1
        train_sum += loss.item() * cond.size(0)
        if pending == args.grad_accum or batch_index == batch_count:
            # A short final group was divided by the full accum count. Rescale to
            # the mean of the batches that are actually in the group.
            if pending != args.grad_accum:
                rescale = args.grad_accum / pending
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(rescale)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            update_ema(ema, model, ema_updates)
            ema_updates += 1
            optimizer.zero_grad()
            pending = 0

    model.eval()
    val_sum = 0.0
    with torch.no_grad():
        for _lr_img, cond, target, label in val_loader:
            cond, target = crop_pair(cond, target, args.crop, center=True)
            cond = cond.to(device) * 2 - 1
            target = target.to(device) * 2 - 1
            label = label.to(device)
            val_sum += model.loss(cond, target, label).item() * cond.size(0)

    train_loss = train_sum / len(train_data)
    val_loss = val_sum / len(val_data)
    probe_psnr = None
    if epoch % PROBE_EVERY == 0:
        probe_psnr = run_probe(ema, val_data, probe_ids, args.crop, device, epoch, probes_dir)
    row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
    if probe_psnr is not None:
        row["probe_psnr"] = probe_psnr
    history.append(row)
    message = f"Epoch {epoch:03d}/{args.epochs}: train loss={train_loss:.5f}, val loss={val_loss:.5f}"
    if probe_psnr is not None:
        message += f", probe PSNR={probe_psnr:.4f} dB"
    print(message)

    payload = checkpoint_payload(
        model, ema, optimizer, epoch, train_loss, val_loss, probe_psnr, ema_updates
    )
    if probe_psnr is not None and math.isfinite(probe_psnr) and probe_psnr > best_psnr:
        best_psnr = probe_psnr
        torch.save(payload, args.checkpoint)
        print(f"Saved best checkpoint: {args.checkpoint}")
    torch.save(payload, last_path)
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
