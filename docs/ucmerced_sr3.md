# ucmerced_sr3.py

`ucmerced_sr3.py` is the dataset the diffusion scripts train and score. `UCMercedTriples` subclasses `UCMercedPairs` from `srcnn.py`, so the split check and the bicubic resize are the same functions the SRCNN baseline uses.

Each item returns the 64x64 low-resolution image at shape `(3, 64, 64)`, the 256x256 bicubic condition, the original 256x256 photo as the target, and an integer class index.

Image values sit in [0, 1], and `train_sr3.py` crops before it rescales the condition and the target to [-1, 1]. The class index is the image's folder name. At init the dataset collects folder names from the train, validation, and test lists, sorts them, and numbers them from zero. UC Merced has 21 names, and a given folder keeps the same index on every split. `step6_report.py` checks that the train and test objects agree on that list before it trains the land-use classifier.

`train_sr3.py` unpacks a batch as `_lr_img, cond, target, label`. The U-Net is conditioned on the bicubic image, the noise step, and the class. The 64x64 tensor is loaded with the batch and then left unused, so the low-resolution content the network sees is the bicubic upsample after the training crop in [train_sr3.md](train_sr3.md).
