# Running the experiment

The entry point is one command. From `dataset/`, with the three weight files in `checkpoints/`:

```
python reproduce_phase1.py
```

That scores bicubic, SRCNN, and both SR3 checkpoints on the 128 center crop of the test split, trains the custom classifier and the ResNet-18 probe, and checks the new means and classifier counts against the tracked JSON in `results/step6/`. It does not train the super-resolution models. `--train` does that first (`prepare_ucmerced.py`, `train_srcnn.py`, and both 20-epoch `train_sr3.py` commands). The reported SR3 checkpoints were trained on a laptop NVIDIA GeForce RTX 4060, and a new training run can fail the check if the test scores move. The sections below are those same steps, one script at a time.

Run the commands below from `dataset/`. Imports are local (`from srcnn import ...`), so Python started one folder up fails on the first import.

`ucmerced/` and `checkpoints/` are gitignored. `prepare_ucmerced.py` downloads the images into `ucmerced/`, and training writes the `.pt` files under `checkpoints/`. The split, the metric files, the plots, and `results/step6/phase1.md` are already in the repo, so you can read the Phase 1 numbers without retraining. Sampling again needs a copy of the weights, because those files are gitignored.

The week-by-week schedule is [docs/schedule.md](docs/schedule.md), and the results table is [dataset/results/step6/phase1.md](dataset/results/step6/phase1.md). Step 7, the WorldStrat fine-tune, is still open, and `dataset/` has no script for it.

Notes on the scripts:

- [docs/prepare_ucmerced.md](docs/prepare_ucmerced.md) is the download and `split.json`.
- [docs/srcnn.md](docs/srcnn.md) is the bicubic pair and the three-layer SRCNN.
- [docs/metrics.md](docs/metrics.md) is PSNR and SSIM.
- [docs/train_srcnn.md](docs/train_srcnn.md) is SRCNN training.
- [docs/evaluate_bicubic_srcnn.md](docs/evaluate_bicubic_srcnn.md) is the bicubic and SRCNN scores, plus the Step 2 plots.
- [docs/ucmerced_sr3.md](docs/ucmerced_sr3.md) is the loader the diffusion code uses.
- [docs/sr3.md](docs/sr3.md) is the U-Net, the noise loss, and DDIM sampling.
- [docs/train_sr3.md](docs/train_sr3.md) is the SR3 training loop, the probe, and `check_step3.py`.
- [docs/evaluate_sr3.md](docs/evaluate_sr3.md) is diffusion scoring.
- [docs/step6_report.md](docs/step6_report.md) is the classifier, the panel, and `phase1.md`.
- [docs/landuse_resnet.md](docs/landuse_resnet.md) is the ResNet-18 probe.

## Setup

```
cd dataset
pip install -r requirements-step2.txt
```

That installs NumPy, Matplotlib, Pillow, scikit-image, PyTorch, torchvision, and lpips. The requirements file pins Pillow to 9.1 or newer and leaves the other versions open. The machine that wrote the tracked test scores is listed in `phase1.md`: Python 3.13.1, NumPy 2.5.1, Pillow 11.2.1, scikit-image 0.26.0, PyTorch 2.15.0, and lpips 0.1.4. Every command after this one assumes the shell is still in `dataset/`.

`train_sr3.py` uses CUDA when it is available, unless you pass `--device`. The land-use classifier inside `step6_report.py` ran on CPU for the tracked report, and that run is fine on CPU. The first time a scoring script computes LPIPS it downloads AlexNet weights if they are not cached.

## 1. Download UC Merced and write the split

```
python prepare_ucmerced.py
```

The script keeps 256x256 images, drops the other 44, and writes `split.json` with seed 612. The file already in the repo is that split: 1,434 train, 311 validation, 311 test, 21 classes. If the images are already extracted and the zip hash matches, the download and the extract are skipped, and the split is written again. The same seed on the same files reproduces the same lists. The shuffle and the per-class cut are explained in [docs/prepare_ucmerced.md](docs/prepare_ucmerced.md).

`make_bicubic_pair` builds the 64x64 input and the 256x256 bicubic condition in memory, from the original photo, when a loader asks for an image. [docs/srcnn.md](docs/srcnn.md) covers that function. The pairs are not written out as a second set of files.

## 2. Score bicubic and train SRCNN

```
python evaluate_bicubic_srcnn.py --method bicubic
python train_srcnn.py
python evaluate_bicubic_srcnn.py --method srcnn
python plot_step2_results.py
```

Bicubic here means the 256 photo resized to 64 and back to 256. SRCNN is the three-layer network from Dong et al. (2016), trained on the training pairs only, and the kept weights are `checkpoints/srcnn_best.pt`, chosen by mean validation PSNR. Plots land in `results/step2/`.

These four commands score the full 256 frame on the 311-image validation split. The tracked validation means are bicubic 25.31 dB PSNR and 0.686 SSIM, and SRCNN 26.17 dB and 0.727 SSIM. The Phase 1 table is the 128 center crop of the test split, so keep that table separate from these validation means. Training is covered in [docs/train_srcnn.md](docs/train_srcnn.md), the scoring script and the plots are in [docs/evaluate_bicubic_srcnn.md](docs/evaluate_bicubic_srcnn.md), and both call [docs/metrics.md](docs/metrics.md) for PSNR and SSIM.

## 3. Check the diffusion step

```
python check_step3.py
```

One training batch runs with the class embedding on, then the same batch runs with it off. The run fails if the label stops affecting the noise prediction while the embedding is on, or starts affecting it while the embedding is off, and a clean run ends with `step 3 check passed`. The check uses a base-32 network, and the models scored later are base 64. The expected prints and the failure cases are at the end of [docs/train_sr3.md](docs/train_sr3.md). The network itself is [docs/sr3.md](docs/sr3.md), and the loader that adds the class index is [docs/ucmerced_sr3.md](docs/ucmerced_sr3.md).

## 4. Train the class-conditioned model

```
python train_sr3.py --residual --crop 128 --epochs 20 --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual
```

Twenty epochs, 128 crops, class embedding on, U-Net base 64, 200 noise steps, min-SNR loss, EMA weights. The network trains on `(target - condition) / 2`, and sampling adds that residual back onto the bicubic image. Flips and 90-degree rotations are applied to the condition and the target together. Batch size 2 and gradient accumulation 8 are defaults, so they are not on the command line. The full loop, including crops, the EMA, and resume, is in [docs/train_sr3.md](docs/train_sr3.md).

Every fifth epoch the script draws one 50-step DDIM sample on eight fixed validation images and overwrites `checkpoints/sr3_residual.pt` when that probe PSNR is the best so far. In `results/residual/sr3_training_history.json` the probe rose at epochs 5, 10, 15, and 20, and epoch 20 is 24.68 dB, so the saved file from that run is the epoch-20 EMA. The file to pass to `--resume` is `checkpoints/sr3_residual_last.pt`, written every epoch.

## 5. Average eight draws on the probe

```
python evaluate_sr3.py --probe --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual-sampling --name avg8 --ddim-steps 50 --samples 8
```

Eight independent 50-step draws, averaged, on those same eight validation crops. The tracked mean is 27.87 dB PSNR, 0.740 SSIM, and 0.257 LPIPS, against bicubic at 28.06 dB and 0.755 SSIM on the same crops. Strips land in `results/residual-sampling/avg8_samples/`. This average is a look at the probe, and the Phase 1 table uses one draw per test image, which is the next scoring step. Flags for both modes are in [docs/evaluate_sr3.md](docs/evaluate_sr3.md).

## 6. Train the class-free model

```
python train_sr3.py --residual --no-class --crop 128 --base 64 --epochs 20 --checkpoint checkpoints/sr3_residual_noclass.pt --results-dir results/residual-noclass
```

Same residual recipe, with the land-use embedding left out of the forward pass, and with a new checkpoint path. `--resume` pointed at `checkpoints/sr3_residual.pt` is rejected, because the class flag on that file would not match the command, and that check is what stops the ablation from loading the conditioned weights.

## 7. Score the test split

```
python evaluate_bicubic_srcnn.py --method bicubic --crop 128 --split-name test
python evaluate_bicubic_srcnn.py --method srcnn --crop 128 --split-name test
python evaluate_sr3.py --split-name test --checkpoint checkpoints/sr3_residual.pt --results-dir results/step6 --name sr3 --ddim-steps 50
python evaluate_sr3.py --split-name test --checkpoint checkpoints/sr3_residual_noclass.pt --results-dir results/step6 --name sr3_noclass --ddim-steps 50
```

All four rows are the 128 center crop of the 311 test images. Diffusion rows are one 50-step DDIM draw per image, seed 612. SRCNN still runs on the full 256 frame, and the 128 crop is applied to its output and to the target, so the pixels match the window the diffusion models were trained on. A full test run of `evaluate_sr3.py` also writes one PNG per image under `results/step6/sr3_predictions/` and `results/step6/sr3_noclass_predictions/`, which is what the next script reads.

## 8. Classifier, panel, and the write-up

```
python step6_report.py
```

The script trains a small land-use CNN on the real high-resolution training photos only (128 center crop, 20 epochs, Adam, learning rate 0.001, seed 612), freezes it, and scores top-1 on the true test crop, the bicubic upsample, and the two saved sample folders. It checks that the per-image CSVs agree with the JSON summaries, then writes `results/step6/panel.png`, `results/step6/phase1.md`, and `results/step6/classifier_test.json`. Architecture, the 1 dB rule, and the panel rows are in [docs/step6_report.md](docs/step6_report.md).

On the tracked test set the class-conditioned samples have LPIPS 0.347 against bicubic at 0.456, and the frozen classifier is right on 169 of 311 images against 125 of 311 for bicubic. PSNR is 23.05 dB against SRCNN at 25.91 dB. The report counts PSNR as close when the gap is 1 dB or less, so that part of the Phase 1 bar is missed. The full table, including the class-free row, is in `phase1.md`.

## Where the commands write

| Step | Main outputs |
| --- | --- |
| `prepare_ucmerced.py` | `ucmerced/`, `split.json` |
| bicubic and SRCNN eval | `results/step2/*_validation_*`, or `results/step6/*_test_*` when the split is test |
| `train_srcnn.py` | `checkpoints/srcnn_best.pt`, `results/step2/srcnn_training_history.json` |
| `train_sr3.py` | the `--checkpoint` path, a `*_last.pt` beside it, `sr3_training_history.json`, probe strips |
| `evaluate_sr3.py` | `{name}_{split}_metrics.json`, a per-image CSV, sample strips, and one PNG per image on a full test run |
| `step6_report.py` | `results/step6/phase1.md`, `panel.png`, `classifier_test.json` |

`checkpoints/` and `ucmerced/` stay out of git, so anyone cloning the repo can read the tables and still needs the `.pt` files, sent separately, before they can sample.
