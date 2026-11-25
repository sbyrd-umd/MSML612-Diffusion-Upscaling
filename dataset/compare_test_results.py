"""Compare bicubic, SRCNN, and SR3 scores on the complete held-out test split."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("bicubic", "srcnn", "sr3")
METRICS = ("psnr", "ssim", "lpips")
PAIRS = (("sr3", "bicubic"), ("sr3", "srcnn"), ("srcnn", "bicubic"))


def read_scores(path):
    scores = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(("image", *METRICS)).issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain image, psnr, ssim, and lpips columns")
        for row in reader:
            image = row["image"]
            if not image or image in scores:
                raise ValueError(f"{path} contains a missing or duplicate image: {image!r}")
            values = {metric: float(row[metric]) for metric in METRICS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{path} contains a non-finite score for {image}")
            scores[image] = values
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "test_metrics")
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    expected_images = split["test"]
    if not expected_images or len(set(expected_images)) != len(expected_images):
        raise ValueError(f"{args.split} has an empty or duplicate test split")
    images = sorted(expected_images)

    scores = {}
    metadata = {}
    methods = {}
    for method in METHODS:
        csv_path = args.results_dir / f"{method}_test_per_image.csv"
        json_path = args.results_dir / f"{method}_test_metrics.json"
        scores[method] = read_scores(csv_path)
        metadata[method] = json.loads(json_path.read_text(encoding="utf-8"))
        if set(scores[method]) != set(images):
            raise ValueError(f"{csv_path} does not match the complete test split in {args.split}")
        if metadata[method]["split"] != "test" or metadata[method]["image_count"] != len(images):
            raise ValueError(f"{json_path} does not describe the same test split")
        methods[method] = {}
        for metric in METRICS:
            values = [scores[method][image][metric] for image in images]
            mean = statistics.fmean(values)
            std = statistics.pstdev(values)
            reported = metadata[method]["metrics"][metric]
            if not (math.isclose(mean, reported["mean"], rel_tol=1e-8, abs_tol=1e-8)
                    and math.isclose(std, reported["std"], rel_tol=1e-8, abs_tol=1e-8)):
                raise ValueError(f"{json_path} {metric} summary does not match {csv_path}")
            methods[method][metric] = {"mean": mean, "std": std}

    networks = {metadata[method]["lpips_network"] for method in METHODS}
    if len(networks) != 1:
        raise ValueError("LPIPS network differs between methods")

    comparisons = {}
    for method, baseline in PAIRS:
        comparisons[f"{method}_over_{baseline}"] = {}
        for metric in METRICS:
            diffs = [scores[method][image][metric] - scores[baseline][image][metric] for image in images]
            wins = sum(diff < 0 if metric == "lpips" else diff > 0 for diff in diffs)
            ties = sum(diff == 0 for diff in diffs)
            comparisons[f"{method}_over_{baseline}"][metric] = {
                "mean_difference": statistics.fmean(diffs),
                "wins": wins,
                "ties": ties,
                "losses": len(images) - wins - ties,
                "fraction_better": wins / len(images),
            }

    sr3 = metadata["sr3"]
    summary = {
        "split": "test",
        "image_count": len(images),
        "lpips_network": metadata["sr3"]["lpips_network"],
        "methods": methods,
        "comparisons": comparisons,
        "sr3_evaluation": {
            key: sr3[key] for key in (
                "checkpoint", "weights", "sampling_steps", "seed", "train_crop",
                "score_size", "comparable_to_full_frame_baselines"
            )
        },
    }

    output = args.output or args.results_dir / "comparison_test_summary.json"
    input_paths = {args.split.resolve()}
    for method in METHODS:
        input_paths.add((args.results_dir / f"{method}_test_metrics.json").resolve())
        input_paths.add((args.results_dir / f"{method}_test_per_image.csv").resolve())
    if output.resolve() in input_paths:
        raise ValueError(f"Output path would overwrite an input file: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Compared {len(images)} held-out test images")
    print(f"{'Method':8s} {'PSNR (dB)':>19s} {'SSIM':>19s} {'LPIPS':>19s}")
    for method in METHODS:
        values = methods[method]
        print(
            f"{method:8s} {values['psnr']['mean']:7.2f} +/- {values['psnr']['std']:5.2f}"
            f" {values['ssim']['mean']:7.3f} +/- {values['ssim']['std']:5.3f}"
            f" {values['lpips']['mean']:7.3f} +/- {values['lpips']['std']:5.3f}"
        )
    print("\nPer-image wins (higher PSNR/SSIM, lower LPIPS):")
    for name, metrics in comparisons.items():
        print(f"  {name}: " + ", ".join(
            f"{metric.upper()} {metrics[metric]['wins']}/{len(images)} "
            f"({metrics[metric]['fraction_better']:.1%})"
            for metric in METRICS
        ))
    if not sr3["comparable_to_full_frame_baselines"]:
        print(
            f"\nWarning: SR3 results flag full-frame baseline comparison as not comparable "
            f"(training crop {sr3['train_crop']}, score size {sr3['score_size']})."
        )
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
