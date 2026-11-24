# Score a trained SR3 checkpoint on a split (val by default).
# PSNR and SSIM come from metrics.py, the same code as the bicubic and SRCNN
# evaluation. LPIPS (AlexNet, from the lpips package) is reported beside them.
# The checkpoint's residual flag selects the sampling path. Weights are the
# saved EMA copy, and sampling is seeded DDIM.
# When the training crop is below 256, the condition and the target are
# center-cropped to that crop before sampling, so the score size matches the
# training crop.
# Writes a JSON summary and a per-image CSV.
# A full test score (no --limit) also writes each prediction as its own PNG
# under {name}_predictions/<class>/<stem>.png. The every-Nth comparison strip
# stays as it is. A later classifier and panel read those PNGs instead of
# sampling again.
# --samples is passed through to SR3.sample and written next to sampling_steps.
# --probe scores the eight validation images the trainer uses, center-cropped
# to the checkpoint crop, and always saves a bicubic | sample | ground-truth strip.

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image

from metrics import image_metrics, summarize_metrics
from srcnn import ROOT
from sr3 import SR3
from ucmerced_sr3 import UCMercedTriples

parser = argparse.ArgumentParser()
parser.add_argument("--split", type=Path, default=ROOT / "split.json")
parser.add_argument("--split-name", default="val", choices=("val", "test"))
parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "sr3_best.pt")
parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "step3")
parser.add_argument("--name", default="sr3")  # prefix for output files
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--ddim-steps", type=int, default=50)  # number of DDIM sampling steps
parser.add_argument(
    "--samples",
    type=int,
    default=1,
    help="average this many independent DDIM chains",
)
parser.add_argument(
    "--probe",
    action="store_true",
    help="score the eight validation images used by the training probe and always save strips",
)
parser.add_argument("--limit", type=int, default=None, help="score only the first N images")
parser.add_argument("--save-every", type=int, default=16)  # save one picture every N images
parser.add_argument("--seed", type=int, default=612)
parser.add_argument("--device", default=None)
args = parser.parse_args()

# Same eight images as train_sr3.PROBE_CLASSES, in that order.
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

# sampling uses random noise, so the seed makes the results repeatable
torch.manual_seed(args.seed)
device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

# build an empty SR3 with the same settings used in training, then load the saved EMA weights
checkpoint = torch.load(args.checkpoint, map_location=device)
residual = bool(checkpoint["residual"]) if "residual" in checkpoint else False
model = SR3(
    checkpoint["steps"],
    checkpoint["base"],
    checkpoint["num_classes"],
    checkpoint["use_class"],
    residual=residual,
).to(device)
weights = checkpoint.get("ema_state_dict", checkpoint["model_state_dict"])
model.load_state_dict(weights)
model.eval()

# The probe is the trainer's validation set. --split-name test stays unused.
scored_split = "val" if args.probe else args.split_name
dataset = UCMercedTriples(args.split, scored_split)


def center_crop_pair(cond, target, crop):
    """Center-crop NCHW condition and target together. A full frame is unchanged."""
    height, width = cond.shape[-2], cond.shape[-1]
    if crop >= height and crop >= width:
        return cond, target
    top = (height - crop) // 2
    left = (width - crop) // 2
    window = (..., slice(top, top + crop), slice(left, left + crop))
    return cond[window], target[window]


def save_rgb(tensor, path):
    """Write one CHW float image in [0, 1] as an 8-bit PNG."""
    array = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def class_indices(names):
    found = {}
    for index, path in enumerate(dataset.paths):
        name = Path(path).parent.name
        if name in names and name not in found:
            found[name] = index
    missing = [name for name in names if name not in found]
    if missing:
        raise SystemExit("no validation image for: " + ", ".join(missing))
    return [found[name] for name in names]


def selected_indices():
    if args.probe:
        return class_indices(PROBE_CLASSES)
    count = min(args.limit or len(dataset), len(dataset))
    if count == 0:
        raise SystemExit(f"the {scored_split} split has no images")
    return list(range(count))


indices = selected_indices()
if "crop" not in checkpoint:
    raise SystemExit(
        "checkpoint is missing crop; the training crop has to be stored "
        "so a cropped run is not scored as a full frame"
    )

if args.samples < 1:
    raise SystemExit("--samples must be at least 1")
if args.ddim_steps < 1:
    raise SystemExit("--ddim-steps must be at least 1")

train_crop = int(checkpoint["crop"])
# Images are square. Cropping to the training crop makes the scored window
# the same size the network was trained on.
frame_size = int(dataset[0][2].shape[-1])
score_size = train_crop if train_crop < frame_size else frame_size
comparable_to_full_frame_baselines = score_size == train_crop
if train_crop < frame_size:
    print(
        f"Center-cropping condition and target from {frame_size} to {train_crop} "
        "so the score matches the training crop."
    )
elif not comparable_to_full_frame_baselines:
    print(
        f"Score size {score_size} differs from the training crop {train_crop}, "
        "so these metrics are not comparable to baselines scored at that crop."
    )

try:
    import lpips
except ImportError as error:
    raise SystemExit(
        "LPIPS scoring needs the lpips package. "
        "Install it with: pip install -r requirements-step2.txt"
    ) from error
perceptual = lpips.LPIPS(net="alex").to(device)
perceptual.eval()

samples_dir = args.results_dir / f"{args.name}_samples"
samples_dir.mkdir(parents=True, exist_ok=True)
# The probe and a --limit run stay strips-only. The full test split is the
# seeded sample the later steps read, one PNG per image.
save_each_prediction = scored_split == "test" and args.limit is None
predictions_dir = args.results_dir / f"{args.name}_predictions"
if save_each_prediction:
    predictions_dir.mkdir(parents=True, exist_ok=True)

rows = []
csv_path = args.results_dir / f"{args.name}_{scored_split}_per_image.csv"

for start in range(0, len(indices), args.batch_size):
    idx = indices[start:start + args.batch_size]
    items = [dataset[i] for i in idx]  # each item: (64x64 input, bicubic, target, class)
    cond = torch.stack([p[1] for p in items])
    target = torch.stack([p[2] for p in items])  # sharp originals, kept in [0, 1]
    cond, target = center_crop_pair(cond, target, train_crop)
    cond = cond.to(device) * 2 - 1  # bicubic images, scaled to [-1, 1]
    label = torch.stack([p[3] for p in items]).to(device)
    # generate sharpened images from noise with DDIM, then scale back to [0, 1]
    pred = ((model.sample(
        cond,
        label,
        args.ddim_steps,
        samples=args.samples,
    ).cpu() + 1) / 2).clamp(0, 1)
    with torch.no_grad():
        distances = perceptual(
            pred.to(device) * 2 - 1,
            target.to(device) * 2 - 1,
        ).flatten()

    # saves a side-by-side picture: bicubic | SR3 | original
    for i, c, t, p in zip(idx, cond.cpu(), target, pred):
        if args.probe or i % args.save_every == 0:
            strip = torch.cat([(c + 1) / 2, p, t], dim=2)  # dim=2 joins them left to right
            stem = Path(dataset.paths[i]).parent.name if args.probe else f"{i:03d}"
            save_rgb(strip, samples_dir / f"{stem}.png")
        if save_each_prediction:
            relative = Path(dataset.paths[i]).with_suffix(".png")
            save_rgb(p, predictions_dir / relative)

    for i, t, p, distance in zip(idx, target, pred, distances.cpu()):
        rows.append(
            {
                "image": dataset.paths[i],
                **image_metrics(t.permute(1, 2, 0).numpy(), p.permute(1, 2, 0).numpy()),
                "lpips": float(distance),
            }
        )
    print(f"Scored {len(rows)}/{len(indices)} images")

    # save scores to csv after each batch
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "psnr", "ssim", "lpips"))
        writer.writeheader()
        writer.writerows(rows)

# average PSNR, SSIM, and LPIPS over all scored images and save the results
summary = summarize_metrics(rows)
metrics_path = args.results_dir / f"{args.name}_{scored_split}_metrics.json"
payload = {
    "method": args.name,
    "split": scored_split,
    "image_count": len(rows),
    "class_embedding": checkpoint["use_class"],
    "residual": residual,
    "sampling_steps": args.ddim_steps,
    "samples": args.samples,
    "train_crop": train_crop,
    "score_size": score_size,
    "comparable_to_full_frame_baselines": comparable_to_full_frame_baselines,
    "lpips_net": "alex",
    "weights": "ema" if "ema_state_dict" in checkpoint else "model_state_dict",
    "training_steps": checkpoint["steps"],
    "seed": args.seed,
    "checkpoint": str(args.checkpoint.resolve()),
    "metrics": summary,
}
if save_each_prediction:
    payload["predictions"] = str(predictions_dir.resolve())
metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

print(f"PSNR: {summary['psnr']['mean']:.4f} +/- {summary['psnr']['std']:.4f} dB")
print(f"SSIM: {summary['ssim']['mean']:.6f} +/- {summary['ssim']['std']:.6f}")
print(f"LPIPS: {summary['lpips']['mean']:.6f} +/- {summary['lpips']['std']:.6f}")
print(f"Summary: {metrics_path}")
print(f"Per-image scores: {csv_path}")
if save_each_prediction:
    print(f"Predictions: {predictions_dir}")
