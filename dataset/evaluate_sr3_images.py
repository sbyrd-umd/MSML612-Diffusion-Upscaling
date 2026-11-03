# Step 3
# Score the trained SR3 model on a split (val by default) using the same
# PSNR/SSIM code (metrics.py) as the bicubic and SRCNN evaluation.
# Writes a JSON summary and a per-image CSV under results/step3/

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image  # NEW: for saving pictures

from metrics import image_metrics, summarize_metrics
from srcnn import ROOT, UCMercedPairs
from sr3 import SR3

parser = argparse.ArgumentParser()
parser.add_argument("--split", type=Path, default=ROOT / "split.json")
parser.add_argument("--split-name", default="val", choices=("val", "test"))
parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "sr3_best.pt")
parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "step3")
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--limit", type=int, default=None, help="score only the first N images")
parser.add_argument("--save-every", type=int, default=16)  #save one picture every N images  
parser.add_argument("--seed", type=int, default=612)
parser.add_argument("--device", default=None)
args = parser.parse_args()

# sampling uses random noise, so the seed makes the results repeatable
torch.manual_seed(args.seed)
device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

# build an empty SR3 with the same settings used in training, then load the saved weights
checkpoint = torch.load(args.checkpoint, map_location=device)
model = SR3(checkpoint["steps"], checkpoint["base"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

dataset = UCMercedPairs(args.split, args.split_name)
count = min(args.limit or len(dataset), len(dataset))

# folder for the comparison pictures (must exist before the loop starts)
samples_dir = args.results_dir / "sr3_samples"
samples_dir.mkdir(parents=True, exist_ok=True)

rows = []

csv_path = args.results_dir / f"sr3_{args.split_name}_per_image.csv"

for start in range(0, count, args.batch_size):
    idx = list(range(start, min(start + args.batch_size, count)))
    pairs = [dataset[i] for i in idx]
    cond = torch.stack([p[0] for p in pairs]).to(device) * 2 - 1  # blurry images, scaled to [-1, 1]
    target = torch.stack([p[1] for p in pairs])  # sharp originals, kept in [0, 1]
    # generate sharpened images from noise, then scale back to [0, 1]
    pred = ((model.sample(cond).cpu() + 1) / 2).clamp(0, 1)

    #saves a side-by-side picture: bicubic | SR3 | original
    for i, c, t, p in zip(idx, cond.cpu(), target, pred):
        if i % args.save_every == 0:
            strip = torch.cat([(c + 1) / 2, p, t], dim=2)  # dim=2 joins them left to right
            array = (strip.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            Image.fromarray(array).save(samples_dir / f"{i:03d}.png")

    for i, t, p in zip(idx, target, pred):
        rows.append(
            {
                "image": dataset.paths[i],
                **image_metrics(t.permute(1, 2, 0).numpy(), p.permute(1, 2, 0).numpy()),
            }
        )
    print(f"Scored {len(rows)}/{count} images")

    #save scores to csv after each batch 
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "psnr", "ssim"))
        writer.writeheader()
        writer.writerows(rows)

# average PSNR/SSIM over all scored images and save the results
summary = summarize_metrics(rows)
args.results_dir.mkdir(parents=True, exist_ok=True)
metrics_path = args.results_dir / f"sr3_{args.split_name}_metrics.json"
csv_path = args.results_dir / f"sr3_{args.split_name}_per_image.csv"
payload = {
    "method": "sr3",
    "split": args.split_name,
    "image_count": len(rows),
    "sampling_steps": checkpoint["steps"],
    "checkpoint": str(args.checkpoint.resolve()),
    "metrics": summary,
}
metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
with csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=("image", "psnr", "ssim"))
    writer.writeheader()
    writer.writerows(rows)

print(f"PSNR: {summary['psnr']['mean']:.4f} +/- {summary['psnr']['std']:.4f} dB")
print(f"SSIM: {summary['ssim']['mean']:.6f} +/- {summary['ssim']['std']:.6f}")
print(f"Summary: {metrics_path}")
print(f"Per-image scores: {csv_path}")