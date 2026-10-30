
# Score the trained SR3 model on validation split
# PSNR/SSIM code (metrics.py) as the bicubic and SRCNN evaluation.
# Writes a JSON summary and a per-image CSV under results/step3/.
import argparse
import csv
import json
from pathlib import Path

import torch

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
parser.add_argument("--seed", type=int, default=612)
parser.add_argument("--device", default=None)
args = parser.parse_args()

# makes the results repeatable
torch.manual_seed(args.seed)
device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

#empty SR3 with the same training settings, then load the saved weights
checkpoint = torch.load(args.checkpoint, map_location=device)
model = SR3(checkpoint["steps"], checkpoint["base"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

dataset = UCMercedPairs(args.split, args.split_name)
count = min(args.limit or len(dataset), len(dataset))
rows = []
for start in range(0, count, args.batch_size):
    idx = list(range(start, min(start + args.batch_size, count)))
    pairs = [dataset[i] for i in idx]
    cond = torch.stack([p[0] for p in pairs]).to(device) * 2 - 1  # blurry images, scaled to [-1, 1]
    target = torch.stack([p[1] for p in pairs])  # sharp originals, kept in [0, 1]
    # generate sharpened images from noise, then scale back to [0, 1]
    pred = ((model.sample(cond).cpu() + 1) / 2).clamp(0, 1)
    for i, t, p in zip(idx, target, pred):
        # permute turns (3, H, W) into (H, W, 3), which metrics.py expects
        rows.append(
            {
                "image": dataset.paths[i],
                **image_metrics(t.permute(1, 2, 0).numpy(), p.permute(1, 2, 0).numpy()),
            }
        )
    print(f"Scored {len(rows)}/{count} images")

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
