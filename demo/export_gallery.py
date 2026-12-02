"""Write the 128 crops the demo page shows, plus data/index.json.

SR3 images are the scored PNGs already in results/step6. This script only
builds the low-res, bicubic, SRCNN, and ground-truth tiles. Run it from
anywhere:

    python demo/export_gallery.py
"""

import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image

DATASET = Path(__file__).resolve().parents[1] / "dataset"
sys.path.insert(0, str(DATASET))

from srcnn import ROOT, SRCNN, image_to_tensor, load_rgb_image, load_split, make_bicubic_pair  # noqa: E402
from step6_report import center_crop_chw, chw_to_hwc, low_res_window, srcnn_crop  # noqa: E402

DEMO = Path(__file__).resolve().parent
DATA = DEMO / "data"
TILES = DATA / "tiles"
CROP = 128
PANEL = (
    "runway/runway81.tif",
    "storagetanks/storagetanks70.tif",
    "baseballdiamond/baseballdiamond12.tif",
)
METHODS = (
    ("bicubic", "bicubic_test"),
    ("srcnn", "srcnn_test"),
    ("sr3", "sr3_test"),
    ("sr3_noclass", "sr3_noclass_test"),
)


def read_csv(path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image = row["image"].replace("\\", "/")
            rows[image] = {
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
                "lpips": float(row["lpips"]),
            }
    return rows


def save_tensor(tensor, path):
    array = (chw_to_hwc(tensor) * 255).round().astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def main():
    split, images_dir = load_split(ROOT / "split.json")
    metrics = {
        key: read_csv(ROOT / "results" / "step6" / f"{stem}_per_image.csv")
        for key, stem in METHODS
    }
    device = torch.device("cpu")
    checkpoint = torch.load(ROOT / "checkpoints" / "srcnn_best.pt", map_location=device)
    srcnn = SRCNN().to(device)
    srcnn.load_state_dict(checkpoint["model_state_dict"])
    srcnn.eval()

    images = []
    for number, relative in enumerate(split["test"], start=1):
        relative = relative.replace("\\", "/")
        photo = load_rgb_image(images_dir / relative)
        low_res, condition = make_bicubic_pair(photo)
        class_name = Path(relative).parent.name
        stem = Path(relative).stem
        folder = TILES / class_name
        folder.mkdir(parents=True, exist_ok=True)
        low_res_window(low_res, CROP).save(folder / f"{stem}_lowres.png")
        save_tensor(center_crop_chw(image_to_tensor(condition), CROP), folder / f"{stem}_bicubic.png")
        save_tensor(srcnn_crop(srcnn, condition, CROP, device), folder / f"{stem}_srcnn.png")
        save_tensor(center_crop_chw(image_to_tensor(photo), CROP), folder / f"{stem}_truth.png")

        for key in metrics:
            if relative not in metrics[key]:
                raise SystemExit(f"{relative} is missing from {key}")
        sr3_png = f"../dataset/results/step6/sr3_predictions/{class_name}/{stem}.png"
        free_png = f"../dataset/results/step6/sr3_noclass_predictions/{class_name}/{stem}.png"
        if not (DEMO / sr3_png).is_file() or not (DEMO / free_png).is_file():
            raise SystemExit(f"missing scored SR3 png for {relative}")

        images.append({
            "image": relative,
            "class_name": class_name,
            "stem": stem,
            "tiles": {
                "lowres": f"data/tiles/{class_name}/{stem}_lowres.png",
                "bicubic": f"data/tiles/{class_name}/{stem}_bicubic.png",
                "srcnn": f"data/tiles/{class_name}/{stem}_srcnn.png",
                "sr3": sr3_png,
                "sr3_noclass": free_png,
                "truth": f"data/tiles/{class_name}/{stem}_truth.png",
            },
            "metrics": {key: metrics[key][relative] for key, _stem in METHODS},
        })
        if number % 50 == 0 or number == len(split["test"]):
            print(f"{number}/{len(split['test'])}", flush=True)

    def lpips_gain(row):
        return row["metrics"]["bicubic"]["lpips"] - row["metrics"]["sr3"]["lpips"]

    def psnr_drop(row):
        return row["metrics"]["srcnn"]["psnr"] - row["metrics"]["sr3"]["psnr"]

    payload = {
        "panel": list(PANEL),
        "best_lpips": max(images, key=lpips_gain)["image"],
        "worst_psnr": max(images, key=psnr_drop)["image"],
        "images": images,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "index.json").write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {DATA / 'index.json'}", flush=True)
    print(f"best LPIPS gain: {payload['best_lpips']}", flush=True)
    print(f"worst PSNR drop: {payload['worst_psnr']}", flush=True)


if __name__ == "__main__":
    main()
