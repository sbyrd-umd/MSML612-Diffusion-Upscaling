# Phase 1

The class-conditioned test scores miss the Phase 1 bar.

LPIPS is 0.347 for the class-conditioned samples and 0.456 for bicubic. Lower LPIPS is better. That part is met.
Top-1 accuracy is 54.3% (169/311) on the class-conditioned samples and 40.2% (125/311) on bicubic. That part is met.
PSNR is 23.05 dB for the class-conditioned samples and 25.91 dB for SRCNN, a gap of 2.86 dB. Close means within 1 dB. That part is missed.
Class-conditioned SSIM is 0.526, below bicubic at 0.673 and SRCNN at 0.717.

## Test metrics

The test split has 311 images. Every number is the 128 center crop, the window the residual models were trained on. Diffusion rows are one seeded 50-step DDIM draw per image (seed 612). Means and spreads come from `summarize_metrics`. The spread is the population standard deviation.

| Method | PSNR (dB) | SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| Bicubic | 25.03 ± 4.63 | 0.673 ± 0.139 | 0.456 ± 0.139 |
| SRCNN | 25.91 ± 4.53 | 0.717 ± 0.132 | 0.360 ± 0.149 |
| Class-conditioned SR3 | 23.05 ± 3.19 | 0.526 ± 0.098 | 0.347 ± 0.109 |
| Class-free SR3 | 23.40 ± 3.09 | 0.567 ± 0.097 | 0.329 ± 0.109 |

PSNR and SSIM are higher when the pixels and the local structure match. LPIPS is lower when the sample looks closer to the photo.

## Classifier

The classifier is a small CNN: four convolutions (32, 64, 128, 128) and a linear layer on a 4×4 map. It trains only on the real high-resolution training photos, center-cropped to 128, for 20 epochs (Adam, learning rate 0.001, seed 612). Bicubic images, generated images, and the test split are not used for training. The weights are then frozen. Class indexes are the sorted folder names from `UCMercedTriples` (21 classes), shared across splits. Training accuracy on those crops was 75.7%.

Top-1 accuracy on the same 128 center crop of the test split:

| Input | Top-1 accuracy |
| --- | ---: |
| Ground truth | 55.3% (172/311) |
| Bicubic | 40.2% (125/311) |
| Class-conditioned SR3 | 54.3% (169/311) |
| Class-free SR3 | 52.4% (163/311) |

The class-free model is the same residual recipe with the land-use embedding left out of the forward pass. Its PSNR is 23.40 dB and its LPIPS is 0.329. Classifier accuracy is 52.4% (163/311) with the embedding off and 54.3% (169/311) with it on. Ground truth on this crop is 55.3% (172/311), which is the ceiling for the probe. Turning the embedding on changes PSNR by -0.35 dB and the number of correct test labels by +6.

## Panel

`panel.png` is one test image from each of runway, storagetanks, and baseballdiamond. The rows are the first test image of that class: `runway/runway81.tif`, `storagetanks/storagetanks70.tif`, `baseballdiamond/baseballdiamond12.tif`. Columns, left to right: the low-resolution input, bicubic, SRCNN, one class-conditioned diffusion sample, and the ground truth. The low-resolution column is the center of the 64×64 input, nearest-neighbor resized to 128, so it covers the same ground as the other columns. Runway is included because the validation probe looked better than bicubic there. Baseballdiamond looked worse. Storagetanks is the third class.

## Setup

Both scored U-Nets have 17,947,971 parameters (base 64, 200 diffusion steps, EMA weights, residual target `(target - condition) / 2`). The frozen classifier has 283,861 parameters. The classifier ran on Windows-11-10.0.26200-SP0, CPU. Library versions from the baseline test score: Python 3.13.1, NumPy 2.5.1, Pillow 11.2.1, scikit-image 0.26.0, PyTorch 2.15.0, lpips 0.1.4 (AlexNet).
