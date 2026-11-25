# Step 3
# Score the trained SR3 model on a split (val by default) using the same
# PSNR/SSIM code (metrics.py) as the bicubic and SRCNN evaluation.
# Writes a JSON summary and a per-image CSV under results/step3/.
# The JSON records the class embedding, the DDIM step count, the training
# crop, and the score size. When the score size differs from the training
# crop, the metrics are marked not comparable to the full-frame baselines.
# Use --name sr3_noclass (and the no-class checkpoint) for the Step 6 model so files don't overwrite.

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from metrics import LPIPSMetric, image_metrics, summarize_metrics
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
parser.add_argument("--use-ema", action="store_true", help="evaluate EMA weights stored in the checkpoint")
parser.add_argument("--lpips", action="store_true", help="also calculate AlexNet LPIPS")
parser.add_argument("--save-predictions", action="store_true", help="save every scored prediction as float32")
parser.add_argument("--limit", type=int, default=None, help="score only the first N images")
parser.add_argument("--save-every", type=int, default=16)  # save one picture every N images
parser.add_argument(
    "--one-per-class",
    action="store_true",
    help="score the first validation image from six land-use classes",
)
parser.add_argument("--seed", type=int, default=612)
parser.add_argument("--device", default=None)
args = parser.parse_args()

# Step 5 looks across classes. The validation list is grouped by class, so a
# small --limit would otherwise show only the first class.
INSPECT_CLASSES = ("runway", "storagetanks", "forest", "agricultural", "harbor", "parkinglot")

if args.split_name == "test":
    print("The test split is reserved for step 6.")

device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
lpips_metric = LPIPSMetric(device) if args.lpips else None
# Reset after LPIPS initialization so enabling it does not change the sampled images.
torch.manual_seed(args.seed)

# build an empty SR3 with the same settings used in training, then load the saved weights
checkpoint = torch.load(args.checkpoint, map_location=device)
if args.use_ema and "ema_state_dict" not in checkpoint:
    raise SystemExit(f"checkpoint {args.checkpoint} does not contain EMA weights")
model = SR3(checkpoint["steps"], checkpoint["base"], checkpoint["num_classes"], checkpoint["use_class"]).to(device)
model.load_state_dict(checkpoint["ema_state_dict" if args.use_ema else "model_state_dict"])
model.eval()

dataset = UCMercedTriples(args.split, args.split_name)


def selected_indices():
    if not args.one_per_class:
        count = min(args.limit or len(dataset), len(dataset))
        if count == 0:
            raise SystemExit(f"the {args.split_name} split has no images")
        return list(range(count))
    found = {}
    for index, path in enumerate(dataset.paths):
        name = Path(path).parent.name
        if name in INSPECT_CLASSES and name not in found:
            found[name] = index
    missing = [name for name in INSPECT_CLASSES if name not in found]
    if missing:
        raise SystemExit("no validation image for: " + ", ".join(missing))
    return [found[name] for name in INSPECT_CLASSES]


indices = selected_indices()
if "crop" not in checkpoint:
    raise SystemExit(
        "checkpoint is missing crop; the training crop has to be stored "
        "so a cropped run is not scored as a full frame"
    )

train_crop = int(checkpoint["crop"])
# Images are square. This is the frame the metrics are computed on.
score_size = int(dataset[0][2].shape[-1])
comparable_to_full_frame_baselines = score_size == train_crop
if not comparable_to_full_frame_baselines:
    print(
        f"Score size {score_size} differs from the training crop {train_crop}, "
        "so these metrics are not comparable to the full-frame baselines."
    )

samples_dir = args.results_dir / f"{args.name}_samples"
samples_dir.mkdir(parents=True, exist_ok=True)

rows = []
csv_path = args.results_dir / f"{args.name}_{args.split_name}_per_image.csv"

for start in range(0, len(indices), args.batch_size):
    idx = indices[start:start + args.batch_size]
    items = [dataset[i] for i in idx]  # each item: (64x64 input, bicubic, target, class)
    cond = torch.stack([p[1] for p in items]).to(device) * 2 - 1  # bicubic images, scaled to [-1, 1]
    target = torch.stack([p[2] for p in items])  # sharp originals, kept in [0, 1]
    label = torch.stack([p[3] for p in items]).to(device)
    # generate sharpened images from noise with DDIM, then scale back to [0, 1]
    pred = ((model.sample(cond, label, args.ddim_steps).cpu() + 1) / 2).clamp(0, 1)

    # saves a side-by-side picture: bicubic | SR3 | original
    for i, c, t, p in zip(idx, cond.cpu(), target, pred):
        if args.one_per_class or i % args.save_every == 0:
            strip = torch.cat([(c + 1) / 2, p, t], dim=2)  # dim=2 joins them left to right
            array = (strip.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            stem = Path(dataset.paths[i]).parent.name if args.one_per_class else f"{i:03d}"
            Image.fromarray(array).save(samples_dir / f"{stem}.png")

    for i, t, p in zip(idx, target, pred):
        target_array = t.permute(1, 2, 0).numpy()
        prediction_array = p.permute(1, 2, 0).numpy()
        row = {"image": dataset.paths[i], **image_metrics(target_array, prediction_array)}
        if lpips_metric is not None:
            row["lpips"] = lpips_metric(target_array, prediction_array)
        if args.save_predictions:
            image_path = Path(dataset.paths[i])
            if image_path.is_absolute() or ".." in image_path.parts:
                raise ValueError(f"Unsafe image path in split: {dataset.paths[i]}")
            relative_path = Path(f"{args.name}_{args.split_name}_predictions") / Path(str(image_path) + ".npy")
            prediction_path = args.results_dir / relative_path
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            with prediction_path.open("wb") as handle:
                np.save(handle, prediction_array, allow_pickle=False)
            row["prediction_file"] = relative_path.as_posix()
            row["prediction_sha256"] = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
        rows.append(row)
    print(f"Scored {len(rows)}/{len(indices)} images")

    # save scores to csv after each batch
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ("image", "psnr", "ssim", "lpips") if args.lpips else ("image", "psnr", "ssim")
        if args.save_predictions:
            fields += ("prediction_file", "prediction_sha256")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

# average PSNR/SSIM over all scored images and save the results
metric_names = ("psnr", "ssim", "lpips") if args.lpips else ("psnr", "ssim")
summary = summarize_metrics(rows, metric_names)
metrics_path = args.results_dir / f"{args.name}_{args.split_name}_metrics.json"
payload = {
    "method": args.name,
    "split": args.split_name,
    "image_count": len(rows),
    "class_embedding": checkpoint["use_class"],
    "sampling_steps": args.ddim_steps,
    "train_crop": train_crop,
    "score_size": score_size,
    "comparable_to_full_frame_baselines": comparable_to_full_frame_baselines,
    "training_steps": checkpoint["steps"],
    "seed": args.seed,
    "checkpoint": str(args.checkpoint.resolve()),
    "weights": "ema" if args.use_ema else "model",
    "ema_decay": checkpoint["ema_decay"] if args.use_ema else None,
    "metrics": summary,
}
if args.lpips:
    payload["lpips_network"] = "alex"
    payload["lpips_version"] = importlib.metadata.version("lpips")
if args.save_predictions:
    payload["prediction_format"] = "npy_float32_hwc"
    payload["per_image_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

print(f"PSNR: {summary['psnr']['mean']:.4f} +/- {summary['psnr']['std']:.4f} dB")
print(f"SSIM: {summary['ssim']['mean']:.6f} +/- {summary['ssim']['std']:.6f}")
if args.lpips:
    print(f"LPIPS: {summary['lpips']['mean']:.6f} +/- {summary['lpips']['std']:.6f}")
print(f"Summary: {metrics_path}")
print(f"Per-image scores: {csv_path}")
