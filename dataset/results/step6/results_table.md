# Step 6 test results

Held-out test set: 311 images. Metrics are mean +/- population standard deviation.
LPIPS is lower-is-better; PSNR, SSIM, and accuracy are higher-is-better.

| Method | PSNR (dB) | SSIM | LPIPS | Classifier accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original | - | - | - | 95.82% (298/311) |
| Bicubic | 24.93 +/- 4.05 | 0.669 +/- 0.131 | 0.488 +/- 0.136 | 87.46% (272/311) |
| SRCNN | 25.73 +/- 3.96 | 0.712 +/- 0.125 | 0.394 +/- 0.147 | 91.00% (283/311) |
| SR3 | 20.19 +/- 3.62 | 0.586 +/- 0.122 | 0.290 +/- 0.094 | 86.82% (270/311) |
| SR3 without class embedding | 20.18 +/- 3.79 | 0.603 +/- 0.119 | 0.274 +/- 0.110 | 89.07% (277/311) |

LPIPS: alex, version 0.1.4.
- SR3: checkpoint `/content/drive/MyDrive/MSML612_runs/20261125_015006/dataset/checkpoints/conditioned/sr3_best.pt`, ema weights, 50 DDIM steps, seed 612; training crop 256, score size 256. Full-frame baseline comparable: True.
- Class-free SR3: checkpoint `/content/drive/MyDrive/MSML612_runs/20261125_015006/dataset/checkpoints/noclass/sr3_best.pt`, ema weights, 50 DDIM steps, seed 612; training crop 256, score size 256. Full-frame baseline comparable: True.

These scores use one saved sample per test image. The SR3 evaluator flags a training crop different from the score size as not comparable to full-frame baselines.
Checkpoint paths are recorded identifiers; classifier summaries do not hash their checkpoint or source metrics, so preserve the original files after evaluation.
