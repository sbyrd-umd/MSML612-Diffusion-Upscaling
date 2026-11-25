"""Create a five-way test panel using the scored, saved SR3 predictions."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_landuse_classifier import load_prediction, load_prediction_rows
from landuse_classifier import load_classification_split
from metrics import image_metrics
from srcnn import ROOT, SRCNN, image_to_tensor, load_rgb_image, make_bicubic_pair

DEFAULT_CLASSES = ("runway", "storagetanks", "forest", "agricultural", "harbor", "parkinglot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--sr3-results-dir", type=Path, required=True)
    parser.add_argument("--srcnn-checkpoint", type=Path, default=ROOT / "checkpoints" / "srcnn_best.pt")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "step6" / "five_way_panel.png")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    split, images_dir, _ = load_classification_split(args.split)
    paths = split["test"]
    _, rows = load_prediction_rows(args.sr3_results_dir, "sr3", "test", paths)
    if len(set(args.classes)) != len(args.classes):
        raise ValueError("Panel classes must be unique")
    selected = []
    for name in args.classes:
        image_path = next((path for path in paths if Path(path).parent.name == name), None)
        if image_path is None:
            raise ValueError(f"No test image for class {name}")
        selected.append(image_path)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.srcnn_checkpoint, map_location=device)
    model = SRCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    fig, axes = plt.subplots(len(selected), 5, figsize=(15, 3 * len(selected)), squeeze=False)
    try:
        for col, title in enumerate(("Low resolution", "Bicubic", "SRCNN", "SR3", "Ground truth")):
            axes[0, col].set_title(title)
        for row_index, image_path in enumerate(selected):
            target = load_rgb_image(images_dir / image_path)
            low, bicubic = make_bicubic_pair(target)
            prediction = load_prediction(args.sr3_results_dir, "sr3", "test", image_path, rows[image_path])
            psnr = image_metrics(np.asarray(target, dtype=np.float32) / 255.0, prediction)["psnr"]
            if not math.isclose(psnr, float(rows[image_path]["psnr"]), rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f"SR3 PSNR does not match the saved prediction and target: {image_path}")
            with torch.no_grad():
                srcnn = model(image_to_tensor(bicubic).unsqueeze(0).to(device)).squeeze(0)
            if not torch.isfinite(srcnn).all():
                raise ValueError(f"SRCNN produced non-finite values for {image_path}")
            srcnn = srcnn.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            for ax, image in zip(axes[row_index], (low, bicubic, srcnn, prediction, target)):
                ax.imshow(image, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
            axes[row_index, 0].set_ylabel(image_path, fontsize=9)
        fig.tight_layout()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"Saved panel: {args.output}")
    print("Selected first test image per class:")
    for path in selected:
        print(f"  {path}")


if __name__ == "__main__":
    main()
