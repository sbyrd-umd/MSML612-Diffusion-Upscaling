"""Compare a frozen classifier on original, bicubic, SRCNN, and saved SR3 images."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from landuse_classifier import create_model, load_classification_split, normalize, split_hash
from metrics import image_metrics
from srcnn import ROOT, SRCNN, image_to_tensor, load_rgb_image, make_bicubic_pair

METHODS = ("original", "bicubic", "sr3")


def load_prediction_rows(results_dir, name, split_name, paths):
    csv_path = results_dir / f"{name}_{split_name}_per_image.csv"
    metrics_path = results_dir / f"{name}_{split_name}_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics["split"] != split_name or metrics["image_count"] != len(paths):
        raise ValueError(f"{metrics_path} does not describe the complete {split_name} split")
    if metrics.get("prediction_format") != "npy_float32_hwc":
        raise ValueError("SR3 evaluation must be rerun with --save-predictions")
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != metrics["per_image_sha256"]:
        raise ValueError(f"{csv_path} does not match its SR3 metrics summary")
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "psnr", "prediction_file", "prediction_sha256"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} is missing prediction fields")
        rows = {}
        for row in reader:
            if not row["image"] or row["image"] in rows:
                raise ValueError(f"{csv_path} contains a missing or duplicate image")
            rows[row["image"]] = row
    if len(set(paths)) != len(paths) or set(rows) != set(paths):
        raise ValueError(f"{csv_path} does not cover the complete {split_name} split")
    return metrics, rows


def load_prediction(results_dir, name, split_name, image_path, row):
    expected = Path(f"{name}_{split_name}_predictions") / Path(image_path + ".npy")
    if row["prediction_file"] != expected.as_posix():
        raise ValueError(f"Unexpected prediction path for {image_path}: {row['prediction_file']}")
    prediction_path = results_dir / expected
    if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != row["prediction_sha256"]:
        raise ValueError(f"SR3 prediction does not match its scored file: {prediction_path}")
    prediction = np.load(prediction_path, allow_pickle=False)
    if (prediction.shape != (256, 256, 3) or prediction.dtype != np.float32
            or not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1):
        raise ValueError(f"Expected a finite 256x256 RGB float32 prediction in [0, 1]: {prediction_path}")
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--split-name", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "landuse_classifier.pt")
    parser.add_argument("--sr3-results-dir", type=Path, required=True)
    parser.add_argument("--sr3-name", default="sr3")
    parser.add_argument("--srcnn-checkpoint", type=Path, default=None, help="include SRCNN using this checkpoint")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "classifier")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    split, images_dir, classes = load_classification_split(args.split)
    paths = split[args.split_name]
    if not paths:
        raise ValueError(f"The {args.split_name} split is empty")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if checkpoint["architecture"] != "resnet18" or checkpoint["classes"] != classes:
        raise ValueError("Classifier architecture or class mapping does not match the split")
    if checkpoint["split_sha256"] != split_hash(args.split):
        raise ValueError("Classifier checkpoint was trained using a different split file")
    model = create_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.requires_grad_(False)
    srcnn = None
    methods = METHODS
    if args.srcnn_checkpoint is not None:
        srcnn_checkpoint = torch.load(args.srcnn_checkpoint, map_location=device)
        srcnn = SRCNN().to(device)
        srcnn.load_state_dict(srcnn_checkpoint["model_state_dict"])
        srcnn.eval()
        srcnn.requires_grad_(False)
        methods = ("original", "bicubic", "srcnn", "sr3")

    metrics_path = args.sr3_results_dir / f"{args.sr3_name}_{args.split_name}_metrics.json"
    metrics, rows = load_prediction_rows(args.sr3_results_dir, args.sr3_name, args.split_name, paths)

    class_to_index = {name: index for index, name in enumerate(classes)}
    correct = {method: 0 for method in methods}
    details = []
    for image_path in paths:
        row = rows[image_path]
        prediction = load_prediction(args.sr3_results_dir, args.sr3_name, args.split_name, image_path, row)

        original_image = load_rgb_image(images_dir / image_path)
        _, bicubic_image = make_bicubic_pair(original_image)
        original = image_to_tensor(original_image)
        target_array = original.permute(1, 2, 0).numpy()
        psnr = image_metrics(target_array, prediction)["psnr"]
        if not math.isclose(psnr, float(row["psnr"]), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"SR3 PSNR does not match the saved prediction and target: {image_path}")
        bicubic = image_to_tensor(bicubic_image)
        inputs = [original, bicubic]
        with torch.no_grad():
            if srcnn is not None:
                srcnn_image = srcnn(bicubic.unsqueeze(0).to(device)).squeeze(0)
                if not torch.isfinite(srcnn_image).all():
                    raise ValueError(f"SRCNN produced non-finite values for {image_path}")
                inputs.append(srcnn_image.clamp(0, 1).cpu())
            inputs.append(torch.from_numpy(prediction).permute(2, 0, 1))
            predicted = model(normalize(torch.stack(inputs).to(device))).argmax(dim=1).cpu().tolist()
        label = Path(image_path).parent.name
        target_index = class_to_index[label]
        detail = {"image": image_path, "label": label}
        for method, index in zip(methods, predicted):
            is_correct = index == target_index
            correct[method] += int(is_correct)
            detail[f"{method}_prediction"] = classes[index]
            detail[f"{method}_correct"] = is_correct
        details.append(detail)

    summary = {
        "split": args.split_name, "image_count": len(paths), "classes": classes,
        "classifier_checkpoint": str(args.checkpoint.resolve()),
        "classifier_validation_accuracy": checkpoint["validation_accuracy"],
        "sr3_metrics": str(metrics_path.resolve()),
        "sr3_checkpoint": metrics["checkpoint"],
        "sr3_weights": metrics["weights"], "sr3_sampling_steps": metrics["sampling_steps"],
        "sr3_seed": metrics["seed"],
        "methods": {
            method: {"correct": correct[method], "accuracy": correct[method] / len(paths)}
            for method in methods
        },
    }
    if args.srcnn_checkpoint is not None:
        summary["srcnn_checkpoint"] = str(args.srcnn_checkpoint.resolve())
    args.results_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"classifier_{args.sr3_name}_{args.split_name}"
    output = args.results_dir / f"{prefix}_accuracy.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    output_csv = args.results_dir / f"{prefix}_per_image.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)
    for method in methods:
        print(f"{method}: {correct[method]}/{len(paths)} = {correct[method] / len(paths):.2%}")
    print(f"Summary: {output}")
    print(f"Per-image results: {output_csv}")


if __name__ == "__main__":
    main()
