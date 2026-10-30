# Step 2 — Bicubic and SRCNN baselines

Step 2 builds the two reference upscalers that the diffusion model has to be compared against later. For each of the 311 validation images, the original 256×256 photo is the answer. Both methods only get to see a blurred copy of it, and PSNR and SSIM measure how close each reconstruction gets.

## What the run actually does

The low-resolution input is made from the real photo: bicubic-shrink it from 256×256 to 64×64, then bicubic-enlarge it back to 256×256. That throws away the fine detail and puts a blurry image back on the original canvas. Nothing is cropped or shifted. The original photo stays the target.

Then each method produces its own 256×256 image, and `dataset/metrics.py` scores that image against the original. The reported number is the mean across all 311 validation images, with the standard deviation showing how much the score moves from one scene to another.

## The two methods

**Bicubic** is ordinary image resizing. Its prediction is that blurry 256×256 image itself. No training, no learned weights. It is the floor: any model that cannot beat it has not recovered detail that simple interpolation missed.

**SRCNN** is a small convolutional network from Dong et al. (2016). It has three layers, with kernel sizes 9, 1, and 5 and 64 then 32 feature maps. It takes the same blurry bicubic image and is trained to output something closer to the sharp original. Training uses only the 1,434 training images, with mean squared error as the loss. After each epoch the validation images are scored, and the saved checkpoint is the one with the highest mean validation PSNR (epoch 49). The validation images never update the weights.

SRCNN is the learned baseline for a specific reason in this project. The WorldStrat satellite paper uses this same architecture, so a later Phase 2 comparison can sit next to published numbers. It is also the PSNR bar in the proposal: the diffusion model should land close to this network on pixel error.

Validation results on the saved split:

| Method | PSNR | SSIM |
| --- | --- | --- |
| Bicubic | 25.31 ± 4.31 dB | 0.686 ± 0.141 |
| SRCNN | 26.17 ± 4.21 dB | 0.727 ± 0.138 |

SRCNN is a bit sharper on both scores. The spread across images is several times larger than that gap, which matches the schedule note that a runway and a forest fail in different ways.

## The two metrics

**PSNR** (peak signal-to-noise ratio) is pixel error, written in decibels. It is a log rescaling of the average squared difference between the prediction and the original:

\[
\mathrm{PSNR} = 10 \log_{10}\left(\frac{1}{\mathrm{MSE}}\right)
\]

Pixels are in \([0, 1]\), so the peak value is 1. Higher is better. A perfect match is infinite. Around 25 dB means the typical pixel is still noticeably off. Because training minimizes mean squared error, and PSNR is just that error flipped into decibels, SRCNN is being trained to win this metric directly. That is also why it is the right check for a failure mode the proposal cares about: a sample can look sharp while moving an edge that was already visible in the low-resolution image, and PSNR drops when pixels do not land in the right place.

**SSIM** (structural similarity) asks whether local patches still look like the same structure. Over small windows it compares brightness, contrast, and the pattern of the pixels, then averages those window scores. It runs from about 0 to 1 here, and closer to 1 is better. Two images can have a similar average pixel error while one keeps edges and the other smears them. SSIM is the score that notices that difference.

## Why this pair

These are the two standard full-reference scores in super-resolution papers, including SRCNN, SR3, and WorldStrat. "Full reference" means the original 256×256 image exists, which it does here because the blur was manufactured from it. They are also deterministic and cheap, so the same functions can score the diffusion samples in Step 6 without training another model.

Bicubic answers "did we beat doing nothing?" SRCNN answers "did we beat the usual small learned upscaler, on the metric that upscaler was trained for?" PSNR answers "are the pixels in the right place?" SSIM answers "is the local structure still there?" Step 6 adds LPIPS and a frozen land-use classifier on top of these, because a diffusion sample can look more realistic while still losing on raw pixel error.
