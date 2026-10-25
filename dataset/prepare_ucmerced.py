# MSML612
# Author: Sawyer Byrd
# AI usage: Used GitHub Copilot to help with Python syntax and comments.
"""Download UC Merced and write a class-stratified split.

    pip install pillow
    python prepare_ucmerced.py

Images land in ucmerced/. The split is split.json next to this file.
Only 256x256 images are kept. Each class is about 70% train, 15% val, 15% test.
"""

import hashlib
import json
import random
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "ucmerced"
ZIP_PATH = DATA_DIR / "UCMerced_LandUse.zip"
SPLIT_PATH = ROOT / "split.json"

URL = (
    "https://huggingface.co/datasets/torchgeo/ucmerced/resolve/"
    "7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip"
)
SHA256 = "06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb"

SEED = 612
IMAGE_SIZE = 256

# this method is important for verifying the integrity of the downloaded file.
# it reads the file in chunks and updates the hash digest, which is then compared to the expected SHA256 hash.
# this keeps the program from using a corrupted or tampered file. 
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # check if the zip file exists and if its SHA256 hash matches the expected value
    if not (ZIP_PATH.exists() and sha256(ZIP_PATH) == SHA256):
        print("downloading UC Merced (about 317 MB)...")
        urllib.request.urlretrieve(URL, ZIP_PATH)   # download the file
    # if it does not match, delete the file and raise an error
    if sha256(ZIP_PATH) != SHA256:
        ZIP_PATH.unlink()
        raise SystemExit("download checksum did not match")
    print(f"ready: {ZIP_PATH}")


def extract():
    # check if the images are already extracted
    images_dir = DATA_DIR / "UCMerced_LandUse" / "Images"
    if images_dir.is_dir():
        return images_dir

    # extract the zip file if the images are not found
    print("extracting...")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(DATA_DIR)
    if not images_dir.is_dir():
        raise SystemExit(f"could not find images at {images_dir}")
    return images_dir


def list_images(images_dir):
    paths = []
    # loop through each class directory and collect all .tif image paths
    for class_dir in sorted(path for path in images_dir.iterdir() if path.is_dir()):
        paths.extend(sorted(class_dir.glob("*.tif")))
    if not paths:
        raise SystemExit(f"no tif images under {images_dir}")
    return paths


def drop_odd_sizes(paths):
    kept = []
    dropped = []
    # look through all images
    for path in paths:
        with Image.open(path) as image:
            size = image.size
        if size == (IMAGE_SIZE, IMAGE_SIZE):    # Keep if the correct size
            kept.append(path)
        else:   # drop if it is not the correct size
            dropped.append(path)
            print(f"drop {path.parent.name}/{path.name} ({size[0]}x{size[1]})")
    return kept, dropped


def split_class(paths):
    """Return train, val, test counts for one class."""
    n_val = round(0.15 * len(paths))    # 15% of the images for validation
    n_test = round(0.15 * len(paths))   # 15% of the images for testing
    n_train = len(paths) - n_val - n_test   # The rest used for training
    
    # check if there are enough images to split into train, val, and test sets
    if min(n_train, n_val, n_test) < 1:
        raise SystemExit(f"not enough images to split: {len(paths)}")
    
    # split
    return paths[:n_train], paths[n_train : n_train + n_val], paths[n_train + n_val :]


def make_split(kept, images_dir):
    by_class = {}
    # group images by class
    for path in kept:
        by_class.setdefault(path.parent.name, []).append(path)

    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    # loop through classes
    for class_name in sorted(by_class):
        group = sorted(by_class[class_name], key=lambda path: path.name)
        rng.shuffle(group)  # shuffle the images in the class
        train, val, test = split_class(group)   # split the images into train, val, and test sets
        # add the relative paths of the images to the corresponding split
        for split_name, group_paths in (("train", train), ("val", val), ("test", test)):
            splits[split_name].extend(
                path.relative_to(images_dir).as_posix() for path in group_paths
            )
    return splits


def main():
    download()
    images_dir = extract()
    paths = list_images(images_dir)
    kept, dropped = drop_odd_sizes(paths)
    splits = make_split(kept, images_dir)

    # write the split to a JSON file
    payload = {
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "images_dir": images_dir.relative_to(ROOT).as_posix(),
        "dropped": [path.relative_to(images_dir).as_posix() for path in dropped],
        **splits,
    }
    SPLIT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"kept {len(kept)}, dropped {len(dropped)}")
    print(
        f"train {len(splits['train'])}, "
        f"val {len(splits['val'])}, "
        f"test {len(splits['test'])}"
    )
    print(f"wrote {SPLIT_PATH}")


if __name__ == "__main__":
    main()
