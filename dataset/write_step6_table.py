"""Write the Step 6 results table from complete, matching test evaluations."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from compare_test_results import METRICS, read_scores
from evaluate_landuse_classifier import load_prediction_rows
from srcnn import ROOT, load_split


def read_metric_result(directory, name, images, saved=False):
    csv_path = directory / f"{name}_test_per_image.csv"
    json_path = directory / f"{name}_test_metrics.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    scores = read_scores(csv_path)
    if data["split"] != "test" or data["image_count"] != len(images) or set(scores) != set(images):
        raise ValueError(f"{json_path} and {csv_path} must cover the complete test split")
    if saved:
        load_prediction_rows(directory, name, "test", images)
    for metric in METRICS:
        values = [scores[image][metric] for image in images]
        reported = data["metrics"][metric]
        if not (math.isclose(statistics.fmean(values), reported["mean"], rel_tol=1e-8, abs_tol=1e-8)
                and math.isclose(statistics.pstdev(values), reported["std"], rel_tol=1e-8, abs_tol=1e-8)):
            raise ValueError(f"{json_path} {metric} summary does not match {csv_path}")
    return data


def read_classifier(directory, name, images, metrics, metrics_path, methods):
    prefix = directory / f"classifier_{name}_test"
    json_path = prefix.with_name(prefix.name + "_accuracy.json")
    csv_path = prefix.with_name(prefix.name + "_per_image.csv")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if data["split"] != "test" or data["image_count"] != len(images):
        raise ValueError(f"{json_path} does not describe the complete test split")
    if Path(data["sr3_metrics"]).resolve() != metrics_path.resolve():
        raise ValueError(f"{json_path} refers to a different SR3 metrics file")
    for classifier_key, metric_key in (("sr3_checkpoint", "checkpoint"), ("sr3_weights", "weights"),
                                       ("sr3_sampling_steps", "sampling_steps"), ("sr3_seed", "seed")):
        if data[classifier_key] != metrics[metric_key]:
            raise ValueError(f"{json_path} does not match {metrics_path} for {classifier_key}")
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "label"} | {f"{method}_{suffix}" for method in methods
                                        for suffix in ("prediction", "correct")}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} is missing classifier columns")
        rows = {}
        for row in reader:
            if not row["image"] or row["image"] in rows:
                raise ValueError(f"{csv_path} contains a missing or duplicate image")
            rows[row["image"]] = row
    if set(rows) != set(images):
        raise ValueError(f"{csv_path} does not cover the complete test split")
    for method in methods:
        correct = 0
        for image, row in rows.items():
            if row["label"] != Path(image).parent.name:
                raise ValueError(f"Incorrect label for {image} in {csv_path}")
            is_correct = row[f"{method}_prediction"] == row["label"]
            if row[f"{method}_correct"] != str(is_correct):
                raise ValueError(f"Inconsistent {method} prediction for {image} in {csv_path}")
            correct += is_correct
        result = data["methods"][method]
        if result["correct"] != correct or not math.isclose(result["accuracy"], correct / len(images)):
            raise ValueError(f"{json_path} {method} accuracy does not match {csv_path}")
    return data, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "results" / "test_metrics")
    parser.add_argument("--sr3-results-dir", type=Path, default=ROOT / "results" / "test_sr3_saved")
    parser.add_argument("--noclass-results-dir", type=Path, default=ROOT / "results" / "test_sr3_noclass_saved")
    parser.add_argument("--classifier-dir", type=Path, default=ROOT / "results" / "classifier_with_srcnn")
    parser.add_argument("--noclass-classifier-dir", type=Path, default=ROOT / "results" / "classifier_noclass")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "step6" / "results_table.md")
    args = parser.parse_args()

    split, _ = load_split(args.split)
    images = split["test"]
    if not images or len(set(images)) != len(images):
        raise ValueError("The test split must be nonempty and contain unique images")
    metrics = {
        "bicubic": read_metric_result(args.baseline_dir, "bicubic", images),
        "srcnn": read_metric_result(args.baseline_dir, "srcnn", images),
        "sr3": read_metric_result(args.sr3_results_dir, "sr3", images, saved=True),
        "sr3_noclass": read_metric_result(args.noclass_results_dir, "sr3_noclass", images, saved=True),
    }
    if metrics["sr3"]["class_embedding"] is not True or metrics["sr3_noclass"]["class_embedding"] is not False:
        raise ValueError("Expected class-conditioned SR3 and class-free SR3 evaluations")
    for field in ("sampling_steps", "seed"):
        if metrics["sr3"][field] != metrics["sr3_noclass"][field]:
            raise ValueError(f"SR3 evaluations use different {field}")
    versions = {(item["lpips_network"], item.get("lpips_version", item.get("versions", {}).get("lpips")))
                for item in metrics.values()}
    if len(versions) != 1 or None in next(iter(versions)):
        raise ValueError("LPIPS network or package version differs between evaluations")

    classifier, rows = read_classifier(
        args.classifier_dir, "sr3", images, metrics["sr3"],
        args.sr3_results_dir / "sr3_test_metrics.json", ("original", "bicubic", "srcnn", "sr3"),
    )
    ablation, ablation_rows = read_classifier(
        args.noclass_classifier_dir, "sr3_noclass", images, metrics["sr3_noclass"],
        args.noclass_results_dir / "sr3_noclass_test_metrics.json", ("original", "bicubic", "sr3"),
    )
    if classifier["classifier_checkpoint"] != ablation["classifier_checkpoint"]:
        raise ValueError("Classifier evaluations use different checkpoints")
    if classifier["srcnn_checkpoint"] != metrics["srcnn"]["checkpoint"]:
        raise ValueError("Classifier and metrics use different SRCNN checkpoints")
    for image in images:
        for method in ("original", "bicubic"):
            if rows[image][f"{method}_prediction"] != ablation_rows[image][f"{method}_prediction"]:
                raise ValueError(f"Classifier predictions differ for {method} on {image}")

    lines = [
        "# Step 6 test results",
        "",
        f"Held-out test set: {len(images)} images. Metrics are mean +/- population standard deviation.",
        "LPIPS is lower-is-better; PSNR, SSIM, and accuracy are higher-is-better.",
        "",
        "| Method | PSNR (dB) | SSIM | LPIPS | Classifier accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    original = classifier["methods"]["original"]
    lines.append(f"| Original | - | - | - | {original['accuracy']:.2%} ({original['correct']}/{len(images)}) |")
    for method, label in (("bicubic", "Bicubic"), ("srcnn", "SRCNN"), ("sr3", "SR3"),
                          ("sr3_noclass", "SR3 without class embedding")):
        result = metrics[method]["metrics"]
        accuracy = (ablation if method == "sr3_noclass" else classifier)["methods"][
            "sr3" if method == "sr3_noclass" else method
        ]
        lines.append(
            f"| {label} | {result['psnr']['mean']:.2f} +/- {result['psnr']['std']:.2f}"
            f" | {result['ssim']['mean']:.3f} +/- {result['ssim']['std']:.3f}"
            f" | {result['lpips']['mean']:.3f} +/- {result['lpips']['std']:.3f}"
            f" | {accuracy['accuracy']:.2%} ({accuracy['correct']}/{len(images)}) |"
        )
    lines.extend(["", f"LPIPS: {next(iter(versions))[0]}, version {next(iter(versions))[1]}."])
    for method, label in (("sr3", "SR3"), ("sr3_noclass", "Class-free SR3")):
        data = metrics[method]
        lines.append(
            f"- {label}: checkpoint `{data['checkpoint']}`, {data['weights']} weights, "
            f"{data['sampling_steps']} DDIM steps, seed {data['seed']}; "
            f"training crop {data['train_crop']}, score size {data['score_size']}. "
            f"Full-frame baseline comparable: {data['comparable_to_full_frame_baselines']}."
        )
    lines.extend([
        "",
        "These scores use one saved sample per test image. The SR3 evaluator flags a training crop "
        "different from the score size as not comparable to full-frame baselines.",
        "Checkpoint paths are recorded identifiers; classifier summaries do not hash their checkpoint "
        "or source metrics, so preserve the original files after evaluation.",
        "",
    ])
    input_paths = {args.split.resolve()}
    for directory, name in ((args.baseline_dir, "bicubic"), (args.baseline_dir, "srcnn"),
                            (args.sr3_results_dir, "sr3"), (args.noclass_results_dir, "sr3_noclass")):
        for suffix in ("metrics.json", "per_image.csv"):
            input_paths.add((directory / f"{name}_test_{suffix}").resolve())
    for directory, name in ((args.classifier_dir, "sr3"), (args.noclass_classifier_dir, "sr3_noclass")):
        for suffix in ("accuracy.json", "per_image.csv"):
            input_paths.add((directory / f"classifier_{name}_test_{suffix}").resolve())
    if args.output.resolve() in input_paths:
        raise ValueError(f"Output path would overwrite an input file: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved results table: {args.output}")


if __name__ == "__main__":
    main()
