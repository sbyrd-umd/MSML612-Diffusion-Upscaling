# Dataset

The full run order is in [../RUNNING.md](../RUNNING.md). Notes on each script are in [../docs/](../docs/).

UC Merced, class-stratified. From this folder:

```
pip install -r requirements-step2.txt
python prepare_ucmerced.py
```

`prepare_ucmerced.py` keeps images that are 256×256, drops the other 44, and writes `split.json` with seed 612 (about 70% train, 15% validation, 15% test within each class). `ucmerced/` is local image data and is gitignored. `split.json` is the split the rest of the project uses.

## Baselines

Bicubic, then the three-layer SRCNN from Dong et al. (2016). Validation is the saved 311-image split at 256×256.

```
python evaluate_bicubic_srcnn.py --method bicubic
python train_srcnn.py
python evaluate_bicubic_srcnn.py --method srcnn
python plot_step2_results.py
```

| Method | PSNR | SSIM |
| --- | --- | --- |
| Bicubic | 25.31 ± 4.31 dB | 0.686 ± 0.141 |
| SRCNN | 26.17 ± 4.21 dB | 0.727 ± 0.138 |

Scores and plots are in `results/step2/`. Checkpoints go in `checkpoints/`, which is gitignored.

## Residual SR3

Class embedding on, U-Net base 64, min-SNR loss, EMA weights. The network diffuses `(target - condition) / 2`. The kept run is 20 epochs at a 128 crop. `checkpoints/sr3_residual.pt` is that checkpoint. The loss curve is `results/residual/sr3_training_history.json`. One 50-step draw on the eight probe images scored 24.68 dB at epoch 20.

```
python train_sr3.py --residual --crop 128 --epochs 20 --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual
```

The reported sample averages eight 50-step draws on those same images (beach, forest, harbor, runway, agricultural, parkinglot, storagetanks, baseballdiamond), center-cropped to 128.

```
python evaluate_sr3.py --probe --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual-sampling --name avg8 --ddim-steps 50 --samples 8
```

Mean on those images: 27.87 dB PSNR, 0.740 SSIM, 0.257 LPIPS. Bicubic on the same eight crops is 28.06 dB and 0.755 SSIM. Strips are in `results/residual-sampling/avg8_samples/`.

`python check_step3.py` runs one training batch with the class embedding on, then the same batch with it off.

## Phase 1 test scores

Held-out test split, 128 center crop, one 50-step sample per image, seed 612. The class-free run is a fresh residual train. It does not resume `checkpoints/sr3_residual.pt`.

```
python train_sr3.py --residual --no-class --crop 128 --base 64 --epochs 20 --checkpoint checkpoints/sr3_residual_noclass.pt --results-dir results/residual-noclass
python evaluate_bicubic_srcnn.py --method bicubic --crop 128 --split-name test
python evaluate_bicubic_srcnn.py --method srcnn --crop 128 --split-name test
python evaluate_sr3.py --split-name test --checkpoint checkpoints/sr3_residual.pt --results-dir results/step6 --name sr3 --ddim-steps 50
python evaluate_sr3.py --split-name test --checkpoint checkpoints/sr3_residual_noclass.pt --results-dir results/step6 --name sr3_noclass --ddim-steps 50
python step6_report.py
```

`step6_report.py` trains a small land-use CNN on the real high-resolution training photos (128 center crop), freezes it, and scores top-1 on the true test crop, the bicubic upsample, and both diffusion samples. It reads the samples from `results/step6/sr3_predictions/` and `results/step6/sr3_noclass_predictions/`. It also writes `results/step6/panel.png` and `results/step6/phase1.md`. Checkpoints stay gitignored. The metrics, the panel, and the write-up are tracked.
