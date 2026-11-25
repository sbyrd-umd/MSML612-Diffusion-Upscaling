"""Shared data and model helpers for the frozen land-use classifier."""

import hashlib
from pathlib import Path

import torch
from torch.utils.data import Dataset

from srcnn import image_to_tensor, load_rgb_image, load_split

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_classification_split(split_path):
    split, images_dir = load_split(split_path)
    partitions = {}
    for name in ("train", "val", "test"):
        paths = split[name]
        if len(set(paths)) != len(paths):
            raise ValueError(f"{split_path} has duplicate {name} images")
        for path in paths:
            parts = Path(path)
            if parts.is_absolute() or ".." in parts.parts or len(parts.parts) != 2:
                raise ValueError(f"Invalid class/image path in {split_path}: {path}")
        partitions[name] = set(paths)
    if any(partitions[a] & partitions[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError(f"{split_path} contains images in multiple partitions")
    classes = sorted({Path(path).parent.name for path in split["train"]})
    if not classes:
        raise ValueError(f"{split_path} has no training classes")
    if any(Path(path).parent.name not in classes for path in split["val"] + split["test"]):
        raise ValueError(f"{split_path} contains a class absent from the training split")
    return split, images_dir, classes


def split_hash(split_path):
    return hashlib.sha256(Path(split_path).read_bytes()).hexdigest()


def normalize(images):
    mean = images.new_tensor(MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(STD).view(1, 3, 1, 1)
    return (images - mean) / std


def create_model(num_classes, pretrained):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


class LandUseDataset(Dataset):
    def __init__(self, split, images_dir, classes, split_name):
        self.paths = split[split_name]
        self.images_dir = images_dir
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        if not self.paths:
            raise ValueError(f"The {split_name} split is empty")
        missing = [path for path in self.paths if not (images_dir / path).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {split_name} images under {images_dir}: {', '.join(missing[:3])}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = load_rgb_image(self.images_dir / path)
        return image_to_tensor(image), self.class_to_index[Path(path).parent.name]
