# Compare bicubic, SRCNN, and SR3 on the same validation images.
# The committed SR3 column is the crop128-100 run in results/sr3/sr3_run.json.
# Reads the per-image PSNR/SSIM CSVs and writes, under results/compare/:
#   comparison_summary.json  mean/std per method and per-image win rates
#   comparison_by_class.csv  mean PSNR/SSIM per land-use class and method
#   comparison_per_image.csv all three methods side by side
# Example: python compare_val_results.py --sr3-csv results/sr3_val_per_image.csv
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("bicubic", "srcnn", "sr3")
METRICS = ("psnr", "ssim")

parser = argparse.ArgumentParser()
parser.add_argument("--bicubic-csv", type=Path, default=ROOT / "results" / "step2" / "bicubic_validation_per_image.csv")
parser.add_argument("--srcnn-csv", type=Path, default=ROOT / "results" / "step2" / "srcnn_validation_per_image.csv")
parser.add_argument("--sr3-csv", type=Path, default=ROOT / "results" / "sr3" / "sr3_val_per_image.csv")
parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "compare")
args = parser.parse_args()


def read_scores(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["image"]: {m: float(row[m]) for m in METRICS} for row in csv.DictReader(handle)}


scores = {
    "bicubic": read_scores(args.bicubic_csv),
    "srcnn": read_scores(args.srcnn_csv),
    "sr3": read_scores(args.sr3_csv),
}
for name, rows in scores.items():
    print(f"{name}: {len(rows)} images")

# only images scored by every method are compared
images = sorted(set.intersection(*(set(rows) for rows in scores.values())))
if not images:
    raise SystemExit("no images are scored by all three methods")
if len({len(rows) for rows in scores.values()}) > 1:
    print(f"Warning: the files differ in size; comparing the {len(images)} shared images.")


def wins(metric, a, b):
    return sum(scores[a][i][metric] > scores[b][i][metric] for i in images) / len(images)


summary = {"image_count": len(images), "methods": {}, "fraction_of_images_better": {}}
for method in METHODS:
    summary["methods"][method] = {
        metric: {
            "mean": statistics.fmean(scores[method][i][metric] for i in images),
            "std": statistics.pstdev(scores[method][i][metric] for i in images),
        }
        for metric in METRICS
    }
for metric in METRICS:
    summary["fraction_of_images_better"][metric] = {
        "sr3_over_bicubic": wins(metric, "sr3", "bicubic"),
        "sr3_over_srcnn": wins(metric, "sr3", "srcnn"),
        "srcnn_over_bicubic": wins(metric, "srcnn", "bicubic"),
    }

summary["top_sr3_images"] = {
    metric: [
        {
            "image": image,
            metric: scores["sr3"][image][metric],
            "method_scores": {
                method: {score_metric: scores[method][image][score_metric] for score_metric in METRICS}
                for method in METHODS
            },
        }
        for image in sorted(images, key=lambda name: scores["sr3"][name][metric], reverse=True)[:10]
    ]
    for metric in METRICS
}

args.results_dir.mkdir(parents=True, exist_ok=True)
(args.results_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

with (args.results_dir / "comparison_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
    fields = ["image"] + [f"{m}_{k}" for k in METRICS for m in METHODS]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for image in images:
        writer.writerow({"image": image, **{f"{m}_{k}": scores[m][image][k] for k in METRICS for m in METHODS}})

by_class = {}
for image in images:
    by_class.setdefault(image.split("/")[0], []).append(image)
class_rows = []
for name, members in sorted(by_class.items()):
    row = {"class": name, "images": len(members)}
    for metric in METRICS:
        for method in METHODS:
            row[f"{method}_{metric}"] = statistics.fmean(scores[method][i][metric] for i in members)
    row["sr3_minus_bicubic_psnr"] = row["sr3_psnr"] - row["bicubic_psnr"]
    class_rows.append(row)
class_rows.sort(key=lambda r: r["sr3_minus_bicubic_psnr"])
with (args.results_dir / "comparison_by_class.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(class_rows[0]))
    writer.writeheader()
    writer.writerows(class_rows)

print(f"\nCompared {len(images)} validation images")
print(f"{'method':8s} {'PSNR (dB)':>16s} {'SSIM':>16s}")
for method in METHODS:
    p = summary["methods"][method]["psnr"]
    s = summary["methods"][method]["ssim"]
    print(f"{method:8s} {p['mean']:8.2f} +/- {p['std']:4.2f} {s['mean']:9.3f} +/- {s['std']:5.3f}")
for metric in METRICS:
    f = summary["fraction_of_images_better"][metric]
    print(
        f"{metric.upper()}: SR3 beats bicubic on {f['sr3_over_bicubic']:.1%}, "
        f"SR3 beats SRCNN on {f['sr3_over_srcnn']:.1%}, SRCNN beats bicubic on {f['srcnn_over_bicubic']:.1%} of images"
    )
for metric in METRICS:
    print(f"\nTop 10 SR3 images by {metric.upper()} (scores across all methods):")
    for rank, result in enumerate(summary["top_sr3_images"][metric], start=1):
        method_scores = " | ".join(
            f"{method}={result['method_scores'][method][metric]:.4f}" for method in METHODS
        )
        print(f"{rank:2d}. {result['image']}: {method_scores}")
print(f"Saved to {args.results_dir}")
