"""ResNet-18 land-use probe for the Phase 1 center crop.

The network starts from ImageNet ResNet-18. Training fine-tunes every
parameter on real high-resolution photos only. Images are center-cropped to
128 before they enter the network, which is the window the Phase 1 table scores.
"""

import hashlib
from pathlib import Path

import torch
from torch.utils.data import Dataset

from srcnn import image_to_tensor, load_rgb_image, load_split

CROP = 128
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def center_crop_chw(tensor, crop):
    """Center-crop a CHW tensor. A crop that covers the frame is a no-op."""
    height, width = tensor.shape[-2:]
    if crop >= height and crop >= width:
        return tensor
    top = (height - crop) // 2
    left = (width - crop) // 2
    return tensor[..., top:top + crop, left:left + crop].contiguous()


def class_names_from_split(split):
    """Sorted folder names across every partition, matching UCMercedTriples."""
    names = sorted(
        {
            Path(path).parent.name
            for key in ("train", "val", "test")
            for path in split[key]
        }
    )
    if not names:
        raise ValueError("The split has no class folders")
    return names


def load_classification_split(split_path):
    """Load split.json and reject a path that appears in more than one partition."""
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
    overlaps = [
        pair
        for pair in (("train", "val"), ("train", "test"), ("val", "test"))
        if partitions[pair[0]] & partitions[pair[1]]
    ]
    if overlaps:
        raise ValueError(f"{split_path} contains images in multiple partitions")
    classes = class_names_from_split(split)
    train_classes = {Path(path).parent.name for path in split["train"]}
    missing = [name for name in classes if name not in train_classes]
    if missing:
        raise ValueError(
            f"{split_path} has classes with no training image: {', '.join(missing)}"
        )
    return split, images_dir, classes


def split_hash(split_path):
    return hashlib.sha256(Path(split_path).read_bytes()).hexdigest()


def normalize(images):
    """ImageNet mean and standard deviation. `images` is NCHW in [0, 1]."""
    mean = images.new_tensor(MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(STD).view(1, 3, 1, 1)
    return (images - mean) / std


def create_model(num_classes, pretrained):
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for the ResNet-18 probe. "
            "Install it with: pip install torchvision"
        ) from exc

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


class LandUseDataset(Dataset):
    """Real photos from one split, center-cropped, with a class index."""

    def __init__(self, split, images_dir, classes, split_name, crop):
        self.paths = split[split_name]
        self.images_dir = images_dir
        self.crop = crop
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        if crop < 1:
            raise ValueError(f"Crop must be positive, got {crop}")
        if not self.paths:
            raise ValueError(f"The {split_name} split is empty")
        missing = [path for path in self.paths if not (images_dir / path).is_file()]
        if missing:
            preview = ", ".join(missing[:3])
            raise FileNotFoundError(
                f"Missing {split_name} images under {images_dir}: {preview}"
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = load_rgb_image(self.images_dir / path)
        crop = center_crop_chw(image_to_tensor(image), self.crop)
        return crop, self.class_to_index[Path(path).parent.name]
