# Phase 1 report for the held-out test split.
# Trains a small land-use CNN on the real high-resolution training photos
# only, center-cropped to 128, then freezes it. Top-1 accuracy is scored on
# that same crop for the true test image, the bicubic upsample, and the two
# saved diffusion samples. DDIM does not run again.
# Also writes a three-row panel and results/step6/phase1.md.
# Mean and spread in that write-up come from summarize_metrics.
#
# From this directory:
#   python step6_report.py

import argparse
import csv
import json
import platform
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from metrics import summarize_metrics
from srcnn import (
    IMAGE_SIZE,
    ROOT,
    SRCNN,
    image_to_tensor,
    load_rgb_image,
    make_bicubic_pair,
)
from sr3 import SR3
from ucmerced_sr3 import UCMercedTriples


CROP = 128
PANEL_CLASSES = ("runway", "storagetanks", "baseballdiamond")
COLUMN_TITLES = ("Low-res", "Bicubic", "SRCNN", "SR3", "Ground truth")
METHOD_FILES = (
    ("bicubic", "bicubic_test"),
    ("srcnn", "srcnn_test"),
    ("sr3", "sr3_test"),
    ("sr3_noclass", "sr3_noclass_test"),
)
METHOD_LABELS = {
    "bicubic": "Bicubic",
    "srcnn": "SRCNN",
    "sr3": "Class-conditioned SR3",
    "sr3_noclass": "Class-free SR3",
}
# A gap of 1 dB or less counts as "PSNR close to SRCNN" for this table.
PSNR_CLOSE_DB = 1.0


class CropDataset(Dataset):
    """Real high-resolution photos, center-cropped, with their class index."""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class LandUseCNN(nn.Module):
    """Four convolutions and a linear layer on a 4x4 feature map.

    The network is only a probe. It is trained on real photos, then frozen.
    """

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, image):
        features = self.features(image)
        return self.classifier(features.flatten(1))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def center_crop_chw(tensor, crop):
    """Center-crop a CHW tensor. A crop that covers the frame is a no-op."""
    height, width = tensor.shape[-2:]
    if crop >= height and crop >= width:
        return tensor
    top = (height - crop) // 2
    left = (width - crop) // 2
    return tensor[..., top:top + crop, left:left + crop]


def low_res_window(low_res, crop, frame=IMAGE_SIZE):
    """Nearest-neighbor view of the low-res input on the scored center crop.

    The 64x64 input covers the full frame. The other panel columns are the
    center `crop`. This takes that same window from the low-res input and
    resizes it to `crop`, so the row lines up and each input pixel stays a block.
    """
    width, height = low_res.size
    if width != height or frame % width != 0:
        raise ValueError(
            f"Expected a square low-res input that divides {frame}, got {low_res.size}"
        )
    scale = frame // width
    if crop % scale != 0:
        raise ValueError(f"Crop {crop} is not a multiple of the low-res scale {scale}")
    window = crop // scale
    offset = (width - window) // 2
    patch = low_res.crop((offset, offset, offset + window, offset + window))
    return patch.resize((crop, crop), Image.Resampling.NEAREST)


def check_low_res_alignment():
    """The center 32x32 of a 64x64 input must become the 128 panel cell."""
    array = np.zeros((64, 64, 3), dtype=np.uint8)
    array[16, 16] = (255, 0, 0)
    array[47, 47] = (0, 255, 0)
    panel = np.asarray(low_res_window(Image.fromarray(array), CROP))
    if panel.shape != (CROP, CROP, 3):
        raise RuntimeError(f"Low-res panel cell has shape {panel.shape}")
    if not np.array_equal(panel[0:4, 0:4, 0], np.full((4, 4), 255)):
        raise RuntimeError("Low-res window does not start at the center 32")
    if not np.array_equal(panel[124:128, 124:128, 1], np.full((4, 4), 255)):
        raise RuntimeError("Low-res window does not end at the center 32")


def class_label(triples, relative):
    return triples.class_to_idx[Path(relative).parent.name]


def load_real_crops(triples, crop):
    images = []
    labels = []
    for relative in triples.paths:
        image = load_rgb_image(triples.images_dir / relative)
        crop_tensor = center_crop_chw(image_to_tensor(image), crop).contiguous()
        images.append(crop_tensor)
        labels.append(class_label(triples, relative))
    return images, labels


def prediction_path(directory, relative):
    return directory / Path(relative).with_suffix(".png")


def require_predictions(directory, paths):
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


def load_png(path, crop):
    with Image.open(path) as image:
        image = image.convert("RGB")
    if image.size != (crop, crop):
        raise ValueError(f"{path} is {image.size[0]}x{image.size[1]}, expected {crop}x{crop}")
    return image_to_tensor(image)


def train_classifier(model, loader, optimizer, device, epochs):
    criterion = nn.CrossEntropyLoss()
    accuracy = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        seen = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch = images.size(0)
            loss_sum += loss.item() * batch
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += batch
        accuracy = correct / seen
        print(
            f"Epoch {epoch:02d}/{epochs}: "
            f"train loss={loss_sum / seen:.4f}, "
            f"train accuracy={accuracy:.3f}",
            flush=True,
        )
    return accuracy


def freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def top1(model, images, labels, device, batch_size):
    correct = 0
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch_images = torch.stack(images[start:start + batch_size]).to(device)
            batch_labels = torch.tensor(
                labels[start:start + batch_size], device=device
            )
            predicted = model(batch_images).argmax(dim=1)
            correct += (predicted == batch_labels).sum().item()
    return {"correct": int(correct), "count": len(images), "accuracy": correct / len(images)}


def first_of_class(paths, class_name):
    for relative in paths:
        if Path(relative).parent.name == class_name:
            return relative
    raise SystemExit(f"No test image for {class_name}")


def chw_to_hwc(tensor):
    return tensor.detach().clamp(0, 1).permute(1, 2, 0).numpy()


def srcnn_crop(model, condition, crop, device):
    """Run SRCNN on the full frame, then center-crop, matching the test score."""
    tensor = image_to_tensor(condition).unsqueeze(0).to(device)
    with torch.no_grad():
        prediction = model(tensor).squeeze(0).cpu()
    return center_crop_chw(prediction, crop).clamp(0, 1)


def save_panel(path, rows):
    """rows is a list of (label, list of five HWC arrays)."""
    figure, axes = plt.subplots(
        len(rows), len(COLUMN_TITLES), figsize=(10, 6.6), constrained_layout=True
    )
    for row_index, (label, images) in enumerate(rows):
        for column, image in enumerate(images):
            axis = axes[row_index, column]
            axis.imshow(np.clip(image, 0.0, 1.0), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row_index == 0:
                axis.set_title(COLUMN_TITLES[column], fontsize=10)
        axes[row_index, 0].set_ylabel(label, fontsize=8)
    figure.suptitle("Phase 1 panel, 128 center crop", fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def load_metric_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        raise ValueError(f"Metric file is empty: {path}")
    rows = []
    for row in raw_rows:
        rows.append(
            {
                "image": row["image"],
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
                "lpips": float(row["lpips"]),
            }
        )
    return rows


def load_summaries(results_dir):
    """Recompute mean and spread from the per-image CSVs."""
    summaries = {}
    payloads = {}
    image_sets = {}
    for key, stem in METHOD_FILES:
        csv_path = results_dir / f"{stem}_per_image.csv"
        json_path = results_dir / f"{stem}_metrics.json"
        if not csv_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(
                f"Missing {csv_path.name} or {json_path.name} under {results_dir}"
            )
        rows = load_metric_rows(csv_path)
        summary = summarize_metrics(rows)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload["image_count"] != len(rows):
            raise SystemExit(
                f"{json_path.name} says {payload['image_count']} images, "
                f"but the CSV has {len(rows)}"
            )
        for metric in ("psnr", "ssim", "lpips"):
            for stat in ("mean", "std"):
                found = summary[metric][stat]
                saved = payload["metrics"][metric][stat]
                if abs(found - saved) > 1e-6:
                    raise SystemExit(
                        f"{stem} {metric} {stat} from summarize_metrics ({found}) "
                        f"disagrees with {json_path.name} ({saved})"
                    )
        summaries[key] = summary
        payloads[key] = payload
        image_sets[key] = [row["image"] for row in rows]
    reference = image_sets["bicubic"]
    for key, images in image_sets.items():
        if images != reference:
            raise SystemExit(f"{key} does not score the same images in the same order as bicubic")
    return summaries, payloads


def parameter_count(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    residual = bool(checkpoint["residual"]) if "residual" in checkpoint else False
    model = SR3(
        checkpoint["steps"],
        checkpoint["base"],
        checkpoint["num_classes"],
        checkpoint["use_class"],
        residual=residual,
    )
    count = sum(parameter.numel() for parameter in model.parameters())
    return count, int(checkpoint["base"])


def format_metric(summary, name, digits):
    stats = summary[name]
    return f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"


def format_accuracy(score):
    return f"{score['accuracy'] * 100:.1f}% ({score['correct']}/{score['count']})"


def part_sentence(met):
    return "That part is met." if met else "That part is missed."


def render_phase1(summaries, payloads, scores, setup, panel_paths):
    bicubic = summaries["bicubic"]
    srcnn = summaries["srcnn"]
    sr3 = summaries["sr3"]
    free = summaries["sr3_noclass"]
    count = scores["ground_truth"]["count"]
    lpips_met = sr3["lpips"]["mean"] < bicubic["lpips"]["mean"]
    accuracy_met = scores["sr3"]["accuracy"] > scores["bicubic"]["accuracy"]
    psnr_gap = srcnn["psnr"]["mean"] - sr3["psnr"]["mean"]
    psnr_met = psnr_gap <= PSNR_CLOSE_DB
    if lpips_met and accuracy_met and psnr_met:
        opening = "The class-conditioned test scores meet the Phase 1 bar."
    else:
        opening = "The class-conditioned test scores miss the Phase 1 bar."

    sampling = payloads["sr3"]
    sample_count = "one" if sampling["samples"] == 1 else str(sampling["samples"])
    versions = payloads["bicubic"]["versions"]
    version_line = (
        f"Python {versions['python']}, NumPy {versions['numpy']}, "
        f"Pillow {versions['pillow']}, scikit-image {versions['scikit_image']}, "
        f"PyTorch {versions['torch']}, lpips {versions['lpips']} (AlexNet)."
    )
    draw = "draw" if sampling["samples"] == 1 else "draws"
    panel_list = ", ".join(f"`{path}`" for path in panel_paths)
    lines = [
        "# Phase 1",
        "",
        opening,
        "",
        (
            f"LPIPS is {sr3['lpips']['mean']:.3f} for the class-conditioned samples "
            f"and {bicubic['lpips']['mean']:.3f} for bicubic. "
            f"Lower LPIPS is better. {part_sentence(lpips_met)}"
        ),
        (
            f"Top-1 accuracy is {format_accuracy(scores['sr3'])} on the "
            f"class-conditioned samples and {format_accuracy(scores['bicubic'])} "
            f"on bicubic. {part_sentence(accuracy_met)}"
        ),
        (
            f"PSNR is {sr3['psnr']['mean']:.2f} dB for the class-conditioned samples "
            f"and {srcnn['psnr']['mean']:.2f} dB for SRCNN, a gap of {psnr_gap:.2f} dB. "
            f"Close means within {PSNR_CLOSE_DB:.0f} dB. {part_sentence(psnr_met)}"
        ),
        (
            f"Class-conditioned SSIM is {sr3['ssim']['mean']:.3f}, "
            f"below bicubic at {bicubic['ssim']['mean']:.3f} "
            f"and SRCNN at {srcnn['ssim']['mean']:.3f}."
        ),
        "",
        "## Test metrics",
        "",
        (
            f"The test split has {count} images. Every number is the {CROP} center crop, "
            "the window the residual models were trained on. Diffusion rows are "
            f"{sample_count} seeded {sampling['sampling_steps']}-step DDIM {draw} "
            f"per image (seed {sampling['seed']}). "
            "Means and spreads come from `summarize_metrics`. The spread is the population standard deviation."
        ),
        "",
        "| Method | PSNR (dB) | SSIM | LPIPS |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in ("bicubic", "srcnn", "sr3", "sr3_noclass"):
        summary = summaries[key]
        lines.append(
            f"| {METHOD_LABELS[key]} | {format_metric(summary, 'psnr', 2)} | "
            f"{format_metric(summary, 'ssim', 3)} | {format_metric(summary, 'lpips', 3)} |"
        )
    lines.extend(
        [
            "",
            "PSNR and SSIM are higher when the pixels and the local structure match. LPIPS is lower when the sample looks closer to the photo.",
            "",
            "## Classifier",
            "",
            (
                "The classifier is a small CNN: four convolutions (32, 64, 128, 128) "
                "and a linear layer on a 4×4 map. It trains only on the real "
                f"high-resolution training photos, center-cropped to {CROP}, for "
                f"{setup['epochs']} epochs (Adam, learning rate {setup['learning_rate']}, "
                f"seed {setup['seed']}). Bicubic images, generated images, and the test "
                "split are not used for training. The weights are then frozen. "
                f"Class indexes are the sorted folder names from `UCMercedTriples` "
                f"({setup['class_count']} classes), shared across splits. "
                f"Training accuracy on those crops was {setup['train_accuracy'] * 100:.1f}%."
            ),
            "",
            "Top-1 accuracy on the same 128 center crop of the test split:",
            "",
            "| Input | Top-1 accuracy |",
            "| --- | ---: |",
            f"| Ground truth | {format_accuracy(scores['ground_truth'])} |",
            f"| Bicubic | {format_accuracy(scores['bicubic'])} |",
            f"| Class-conditioned SR3 | {format_accuracy(scores['sr3'])} |",
            f"| Class-free SR3 | {format_accuracy(scores['sr3_noclass'])} |",
            "",
            (
                "The class-free model is the same residual recipe with the land-use "
                "embedding left out of the forward pass. "
                f"Its PSNR is {free['psnr']['mean']:.2f} dB and its LPIPS is {free['lpips']['mean']:.3f}. "
                f"Classifier accuracy is {format_accuracy(scores['sr3_noclass'])} "
                f"with the embedding off and {format_accuracy(scores['sr3'])} with it on. "
                f"Ground truth on this crop is {format_accuracy(scores['ground_truth'])}, "
                "which is the ceiling for the probe. "
                "Turning the embedding on changes PSNR by "
                f"{sr3['psnr']['mean'] - free['psnr']['mean']:+.2f} dB and the number "
                f"of correct test labels by {scores['sr3']['correct'] - scores['sr3_noclass']['correct']:+d}."
            ),
            "",
            "## Panel",
            "",
            (
                f"`panel.png` is one test image from each of runway, storagetanks, "
                f"and baseballdiamond. The rows are the first test image of that class: "
                f"{panel_list}. Columns, left to right: the low-resolution input, bicubic, "
                "SRCNN, one class-conditioned diffusion sample, and the ground truth. "
                "The low-resolution column is the center of the 64×64 input, "
                "nearest-neighbor resized to 128, so it covers the same ground as the other columns. "
                "Runway is included because the validation probe looked better than bicubic there. "
                "Baseballdiamond looked worse. Storagetanks is the third class."
            ),
            "",
            "## Setup",
            "",
            (
                f"Both scored U-Nets have {setup['sr3_parameters']:,} parameters "
                f"(base {setup['base']}, {setup['training_steps']} diffusion steps, "
                "EMA weights, residual target `(target - condition) / 2`). "
                f"The frozen classifier has {setup['classifier_parameters']:,} parameters. "
                f"The classifier ran on {setup['device']}. "
                f"Library versions from the baseline test score: {version_line}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the frozen land-use classifier, write the Phase 1 panel, and write phase1.md."
    )
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "step6")
    parser.add_argument(
        "--srcnn-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "srcnn_best.pt",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=612)
    parser.add_argument("--crop", type=int, default=CROP)
    parser.add_argument("--device", default=None, help="For example: cpu or cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.crop < 1 or args.crop > IMAGE_SIZE:
        parser.error(f"--crop must be between 1 and {IMAGE_SIZE}")
    return args


def main():
    args = parse_args()
    if args.crop != CROP:
        raise SystemExit(
            f"The saved diffusion PNGs are {CROP}x{CROP}. This report expects --crop {CROP}."
        )
    check_low_res_alignment()
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results_dir = Path(args.results_dir)
    summaries, payloads = load_summaries(results_dir)
    for field in ("samples", "sampling_steps", "seed", "training_steps"):
        if payloads["sr3"][field] != payloads["sr3_noclass"][field]:
            raise SystemExit(
                f"The two SR3 scores disagree on {field}: "
                f"{payloads['sr3'][field]} vs {payloads['sr3_noclass'][field]}"
            )

    train_data = UCMercedTriples(args.split, "train")
    test_data = UCMercedTriples(args.split, "test")
    if len(train_data.class_names) != 21:
        raise SystemExit(f"Expected 21 classes, found {len(train_data.class_names)}")
    if test_data.class_names != train_data.class_names:
        raise SystemExit("Class indexes differ between the train and test splits")
    overlap = set(train_data.paths) & set(test_data.paths)
    if overlap:
        raise SystemExit(f"Train and test share an image: {sorted(overlap)[0]}")

    class_dir = results_dir / "sr3_predictions"
    free_dir = results_dir / "sr3_noclass_predictions"
    require_predictions(class_dir, test_data.paths)
    require_predictions(free_dir, test_data.paths)
    print("Counting U-Net parameters from the two checkpoints.", flush=True)
    sr3_parameters, base = parameter_count(Path(payloads["sr3"]["checkpoint"]))
    free_parameters, free_base = parameter_count(Path(payloads["sr3_noclass"]["checkpoint"]))
    if sr3_parameters != free_parameters or base != free_base:
        raise SystemExit(
            f"Expected the same U-Net, found {sr3_parameters} parameters at base {base} "
            f"and {free_parameters} at base {free_base}"
        )
    if not args.srcnn_checkpoint.is_file():
        raise FileNotFoundError(
            f"SRCNN checkpoint not found: {args.srcnn_checkpoint}. Train it with train_srcnn.py."
        )

    print(
        f"Device: {device}. Loading {len(train_data)} training crops "
        f"and {len(test_data)} test images.",
        flush=True,
    )
    train_images, train_labels = load_real_crops(train_data, args.crop)
    model = LandUseCNN(len(train_data.class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(
        CropDataset(train_images, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
    )
    train_accuracy = train_classifier(model, loader, optimizer, device, args.epochs)
    freeze(model)
    print("Classifier frozen. Scoring the test crops.", flush=True)

    truth_images = []
    bicubic_images = []
    class_images = []
    free_images = []
    test_labels = []
    for relative in test_data.paths:
        image = load_rgb_image(test_data.images_dir / relative)
        _low_res, condition = make_bicubic_pair(image)
        truth_images.append(center_crop_chw(image_to_tensor(image), args.crop).contiguous())
        bicubic_images.append(
            center_crop_chw(image_to_tensor(condition), args.crop).contiguous()
        )
        class_images.append(load_png(prediction_path(class_dir, relative), args.crop))
        free_images.append(load_png(prediction_path(free_dir, relative), args.crop))
        test_labels.append(class_label(test_data, relative))

    scores = {
        "ground_truth": top1(model, truth_images, test_labels, device, args.batch_size),
        "bicubic": top1(model, bicubic_images, test_labels, device, args.batch_size),
        "sr3": top1(model, class_images, test_labels, device, args.batch_size),
        "sr3_noclass": top1(model, free_images, test_labels, device, args.batch_size),
    }
    for name, score in scores.items():
        print(
            f"{name}: {format_accuracy(score)}",
            flush=True,
        )

    checkpoint = torch.load(args.srcnn_checkpoint, map_location=device)
    srcnn = SRCNN().to(device)
    srcnn.load_state_dict(checkpoint["model_state_dict"])
    srcnn.eval()

    panel_rows = []
    panel_paths = []
    for class_name in PANEL_CLASSES:
        relative = first_of_class(test_data.paths, class_name)
        image = load_rgb_image(test_data.images_dir / relative)
        low_res, condition = make_bicubic_pair(image)
        low_cell = np.asarray(low_res_window(low_res, args.crop), dtype=np.float32) / 255.0
        bicubic_cell = chw_to_hwc(center_crop_chw(image_to_tensor(condition), args.crop))
        srcnn_cell = chw_to_hwc(srcnn_crop(srcnn, condition, args.crop, device))
        sample_cell = chw_to_hwc(load_png(prediction_path(class_dir, relative), args.crop))
        truth_cell = chw_to_hwc(center_crop_chw(image_to_tensor(image), args.crop))
        stem = Path(relative).stem
        panel_rows.append(
            (f"{class_name}\n{stem}", [low_cell, bicubic_cell, srcnn_cell, sample_cell, truth_cell])
        )
        panel_paths.append(relative)

    panel_path = results_dir / "panel.png"
    save_panel(panel_path, panel_rows)

    if scores["ground_truth"]["count"] != payloads["bicubic"]["image_count"]:
        raise SystemExit("Classifier test count does not match the metric files")

    device_name = platform.platform()
    if device.type == "cuda":
        device_name = f"{device_name}, {torch.cuda.get_device_name(device)}"
    else:
        device_name = f"{device_name}, CPU"

    setup = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "class_count": len(train_data.class_names),
        "class_names": train_data.class_names,
        "train_images": len(train_images),
        "train_accuracy": train_accuracy,
        "classifier_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "sr3_parameters": sr3_parameters,
        "base": base,
        "training_steps": payloads["sr3"]["training_steps"],
        "device": device_name,
    }
    report_path = results_dir / "phase1.md"
    report_path.write_text(
        render_phase1(summaries, payloads, scores, setup, panel_paths),
        encoding="utf-8",
    )
    classifier_path = results_dir / "classifier_test.json"
    payload = {
        "crop": args.crop,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "trained_on": "real high-resolution training images, center crop, then frozen",
        "train_images": len(train_images),
        "train_accuracy": train_accuracy,
        "test_images": len(test_data.paths),
        "class_count": len(train_data.class_names),
        "class_names": train_data.class_names,
        "accuracies": scores,
        "panel": panel_path.name,
        "panel_images": panel_paths,
        "device": device_name,
    }
    classifier_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Panel: {panel_path}", flush=True)
    print(f"Write-up: {report_path}", flush=True)
    print(f"Classifier scores: {classifier_path}", flush=True)


if __name__ == "__main__":
    main()
