# Wraps UCMercedPairs from srcnn.py (which stays unchanged)
# returns (64x64 input, 256x256 bicubic condition, 256x256 target, class index).
# The class is the name of the image's folder (e.g. "agricultural"); indices come from the
# sorted folder names over train + val + test, so they are the same in every split.
from pathlib import Path

import torch

from srcnn import UCMercedPairs, load_split, load_rgb_image, make_bicubic_pair, image_to_tensor


class UCMercedTriples(UCMercedPairs):
    def __init__(self, split_path, split_name="train"):
        super().__init__(split_path, split_name)
        split, _ = load_split(split_path)
        names = sorted({Path(p).parent.name for k in ("train", "val", "test") for p in split[k]})
        self.class_names = names
        self.class_to_idx = {n: i for i, n in enumerate(names)}

    def __getitem__(self, index):
        relative_path = self.paths[index]
        target_image = load_rgb_image(self.images_dir / relative_path)
        low_res, condition_image = make_bicubic_pair(target_image)
        label = self.class_to_idx[Path(relative_path).parent.name]
        return (
            image_to_tensor(low_res),
            image_to_tensor(condition_image),
            image_to_tensor(target_image),
            torch.tensor(label),
        )
