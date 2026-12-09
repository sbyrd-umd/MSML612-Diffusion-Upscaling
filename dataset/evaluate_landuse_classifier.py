"""Score a frozen ResNet-18 probe on the Phase 1 test crops.

Ground truth and bicubic are center-cropped from the original photo and from
the 256 bicubic upsample. SRCNN is run on the full frame and then cropped, the
same window evaluate_bicubic_srcnn.py scores. The two SR3 rows are the saved
128 PNGs from evaluate_sr3.py. The probe is not trained on any of these images.

From this directory, after train_landuse_classifier.py:

    python evaluate_landuse_classifier.py
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from landuse_classifier import (
    CROP,
    center_crop_chw,
    create_model,
    load_classification_split,
    normalize,
    split_hash,
)
from srcnn import ROOT, SRCNN, image_to_tensor, load_rgb_image, make_bicubic_pair

METHODS = ("ground_truth", "bicubic", "srcnn", "sr3", "sr3_noclass")


def repo_path(path):
    """Path relative to dataset/ when the file lives in this checkout."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def prediction_path(directory, relative):
    return directory / Path(relative).with_suffix(".png")


def load_png(path, crop):
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
    if image.size != (crop, crop):
        raise ValueError(
            f"{path} is {image.size[0]}x{image.size[1]}, expected {crop}x{crop}"
        )
    return image_to_tensor(image)


def require_predictions(directory, paths, crop):
    missing = [
        str(prediction_path(directory, relative))
        for relative in paths
        if not prediction_path(directory, relative).is_file()
    ]
    if missing:
        preview = ", ".join(missing[:3])
        raise FileNotFoundError(
            f"{len(missing)} prediction PNG(s) missing under {directory}: {preview}"
        )
    return [load_png(prediction_path(directory, relative), crop) for relative in paths]


def csv_images(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "image" not in rows[0]:
        raise ValueError(f"{path} has no image column")
    return [row["image"] for row in rows]


def check_sr3_metrics(results_dir, name, split_name, paths, crop):
    json_path = results_dir / f"{name}_{split_name}_metrics.json"
    csv_path = results_dir / f"{name}_{split_name}_per_image.csv"
    if not json_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(f"Missing {json_path.name} or {csv_path.name} under {results_dir}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    images = csv_images(csv_path)
    if payload.get("split") != split_name or payload.get("image_count") != len(paths):
        raise ValueError(f"{json_path} does not describe the complete {split_name} split")
    if int(payload.get("score_size", crop)) != crop or int(payload.get("train_crop", crop)) != crop:
        raise ValueError(f"{json_path} is not scored at the {crop} center crop")
    if images != list(paths):
        raise ValueError(f"{csv_path} does not list the {split_name} split in order")
    return payload


def score_batches(model, images, labels, device, batch_size):
    correct = 0
    predicted_all = []
    label_tensor = torch.tensor(labels)
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.stack(images[start:start + batch_size]).to(device)
            predicted = model(normalize(batch)).argmax(dim=1).cpu()
            expected = label_tensor[start:start + batch_size]
            correct += (predicted == expected).sum().item()
            predicted_all.extend(predicted.tolist())
    count = len(images)
    return {
        "correct": int(correct),
        "count": count,
        "accuracy": correct / count,
    }, predicted_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--split-name", choices=("val", "test"), default="test")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "resnet18_landuse.pt",
    )
    parser.add_argument("--srcnn-checkpoint", type=Path, default=ROOT / "checkpoints" / "srcnn_best.pt")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "step6")
    parser.add_argument("--sr3-name", default="sr3")
    parser.add_argument("--sr3-noclass-name", default="sr3_noclass")
    parser.add_argument("--crop", type=int, default=CROP)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.crop < 1 or args.batch_size < 1:
        parser.error("--crop and --batch-size must be positive")

    split, images_dir, classes = load_classification_split(args.split)
    paths = split[args.split_name]
    if not paths:
        raise ValueError(f"The {args.split_name} split is empty")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != "resnet18" or checkpoint.get("classes") != classes:
        raise ValueError("Classifier architecture or class mapping does not match the split")
    if checkpoint.get("split_sha256") != split_hash(args.split):
        raise ValueError("Classifier checkpoint was trained using a different split file")
    if int(checkpoint.get("crop", -1)) != args.crop:
        raise ValueError(
            f"Checkpoint crop is {checkpoint.get('crop')}, and this score asked for {args.crop}"
        )

    class_dir = args.results_dir / f"{args.sr3_name}_predictions"
    free_dir = args.results_dir / f"{args.sr3_noclass_name}_predictions"
    sr3_metrics = check_sr3_metrics(args.results_dir, args.sr3_name, args.split_name, paths, args.crop)
    free_metrics = check_sr3_metrics(
        args.results_dir, args.sr3_noclass_name, args.split_name, paths, args.crop
    )
    sr3_images = require_predictions(class_dir, paths, args.crop)
    free_images = require_predictions(free_dir, paths, args.crop)

    model = create_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.requires_grad_(False)

    srcnn_checkpoint = torch.load(args.srcnn_checkpoint, map_location="cpu", weights_only=False)
    srcnn = SRCNN().to(device)
    srcnn.load_state_dict(srcnn_checkpoint["model_state_dict"])
    srcnn.eval()
    srcnn.requires_grad_(False)

    class_to_index = {name: index for index, name in enumerate(classes)}
    originals = []
    bicubics = []
    srcnns = []
    labels = []
    for relative in paths:
        original_image = load_rgb_image(images_dir / relative)
        _, bicubic_image = make_bicubic_pair(original_image)
        originals.append(center_crop_chw(image_to_tensor(original_image), args.crop))
        bicubics.append(center_crop_chw(image_to_tensor(bicubic_image), args.crop))
        condition = image_to_tensor(bicubic_image).unsqueeze(0).to(device)
        with torch.no_grad():
            prediction = srcnn(condition).squeeze(0).cpu()
        if not torch.isfinite(prediction).all():
            raise ValueError(f"SRCNN produced non-finite values for {relative}")
        srcnns.append(center_crop_chw(prediction, args.crop).clamp(0, 1))
        labels.append(class_to_index[Path(relative).parent.name])

    bundles = {
        "ground_truth": originals,
        "bicubic": bicubics,
        "srcnn": srcnns,
        "sr3": sr3_images,
        "sr3_noclass": free_images,
    }
    accuracies = {}
    predicted = {}
    for method in METHODS:
        accuracies[method], predicted[method] = score_batches(
            model, bundles[method], labels, device, args.batch_size
        )
        score = accuracies[method]
        print(
            f"{method}: {score['correct']}/{score['count']} = {score['accuracy']:.2%}",
            flush=True,
        )

    details = []
    for index, relative in enumerate(paths):
        label = Path(relative).parent.name
        detail = {"image": relative, "label": label}
        for method in METHODS:
            guess = classes[predicted[method][index]]
            detail[f"{method}_prediction"] = guess
            detail[f"{method}_correct"] = guess == label
        details.append(detail)

    summary = {
        "architecture": "resnet18",
        "pretrained_weights": checkpoint.get("pretrained_weights", "IMAGENET1K_V1"),
        "trainable": checkpoint.get("trainable", "all parameters"),
        "crop": args.crop,
        "epochs": checkpoint.get("epochs"),
        "best_epoch": checkpoint.get("epoch"),
        "batch_size": checkpoint.get("batch_size"),
        "learning_rate": checkpoint.get("learning_rate"),
        "seed": checkpoint.get("seed"),
        "trained_on": "real high-resolution training images, center crop, then frozen",
        "train_images": checkpoint.get("train_images"),
        "validation_images": checkpoint.get("validation_images"),
        "validation_accuracy": checkpoint.get("validation_accuracy"),
        "test_images": len(paths),
        "split": args.split_name,
        "class_count": len(classes),
        "class_names": classes,
        "accuracies": accuracies,
        "checkpoint": repo_path(args.checkpoint),
        "srcnn_checkpoint": repo_path(args.srcnn_checkpoint),
        "sr3_predictions": repo_path(class_dir),
        "sr3_noclass_predictions": repo_path(free_dir),
        "sr3_sampling_steps": sr3_metrics.get("sampling_steps"),
        "sr3_seed": sr3_metrics.get("seed"),
        "sr3_noclass_sampling_steps": free_metrics.get("sampling_steps"),
        "sr3_noclass_seed": free_metrics.get("seed"),
        "train_device": checkpoint.get("device"),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    output = args.results_dir / "resnet18_test.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    output_csv = args.results_dir / "resnet18_test_per_image.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)
    print(f"Summary: {output}")
    print(f"Per-image results: {output_csv}")


if __name__ == "__main__":
    main()
