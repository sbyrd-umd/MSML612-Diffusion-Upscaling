
# MSML 612
# Author: Taner Bulbul
# AI usage: Used GitHub Copilot to help with Python syntax and graphs.
"""Data preparation helpers and the SRCNN baseline for Step 2.

This module reads image paths from the project's fixed ``split.json`` and
constructs the low-resolution/bicubic pairs when requested, rather than
writing duplicate image files to disk. Each 256x256 UC Merced RGB target is
bicubic-downsampled to 64x64 and enlarged back to 256x256; the enlarged image
is the model input and the original image is the target. Images become
PyTorch tensors with channel-first shape ``(3, 256, 256)`` and values in
``[0, 1]``.

``UCMercedPairs`` provides these pairs to PyTorch data loaders using the
requested train, validation, or test partition. ``SRCNN`` defines the
three-convolution 9-1-5 network used as the learned super-resolution baseline.
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset


IMAGE_SIZE = 256
LOW_RES_SIZE = 64
ROOT = Path(__file__).resolve().parent
SPLIT_PATH = ROOT / "split.json"


def load_split(split_path=SPLIT_PATH):
    """Load the saved split and resolve its image directory."""
    split_path = Path(split_path)
    with split_path.open(encoding="utf-8") as handle:
        split = json.load(handle)

    images_dir = split_path.parent / split["images_dir"]
    for name in ("train", "val", "test"):
        if not isinstance(split.get(name), list):
            raise ValueError(f"{split_path} must contain a '{name}' list")
    if split.get("image_size") != IMAGE_SIZE:
        raise ValueError(
            f"Expected split image_size={IMAGE_SIZE}, got {split.get('image_size')}"
        )

    return split, images_dir


def load_rgb_image(path):
    """Load a UC Merced image as an RGB PIL image."""
    with Image.open(path) as image:
        image = image.convert("RGB")
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Expected a {IMAGE_SIZE}x{IMAGE_SIZE} image at {path}, got {image.size}"
        )
    return image


def make_bicubic_pair(image):
    """Return its 64x64 input and 256x256 bicubic-upsampled condition."""
    low_res = image.resize(
        (LOW_RES_SIZE, LOW_RES_SIZE), Image.Resampling.BICUBIC
    )
    condition = low_res.resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC
    )
    return low_res, condition


def image_to_tensor(image):
    """Convert an RGB PIL image to a float tensor in [0, 1], shaped CxHxW."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class UCMercedPairs(Dataset):
    """On-the-fly bicubic pairs from one fixed split in split.json."""

    def __init__(self, split_path=SPLIT_PATH, split_name="train"):
        split, self.images_dir = load_split(split_path)
        if split_name not in ("train", "val", "test"):
            raise ValueError(f"Unknown split name: {split_name}")
        self.paths = split[split_name]
        self.split_name = split_name

        if not self.images_dir.is_dir():
            raise FileNotFoundError(
                f"UC Merced images not found at {self.images_dir}. "
                "Run prepare_ucmerced.py first."
            )
        missing = [
            relative_path
            for relative_path in self.paths
            if not (self.images_dir / relative_path).is_file()
        ]
        if missing:
            preview = ", ".join(missing[:3])
            raise FileNotFoundError(
                f"{len(missing)} image(s) from the {split_name} split are missing "
                f"under {self.images_dir}: {preview}"
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        relative_path = self.paths[index]
        target_image = load_rgb_image(self.images_dir / relative_path)
        _, condition_image = make_bicubic_pair(target_image)
        return image_to_tensor(condition_image), image_to_tensor(target_image)


class SRCNN(nn.Module):
    """Three-convolution RGB SRCNN with same-size output."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=5, padding=2),
        )

    def forward(self, image):
        return self.layers(image)
