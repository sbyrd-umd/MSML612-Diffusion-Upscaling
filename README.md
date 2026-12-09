# Conditional Diffusion Upscaling of Aerial and Satellite Imagery

MSML 612 class project. Team: Sawyer Byrd, Taner Bulbul, Jude Baffoe-Bonnie.

Phase 1 trains an [SR3](https://arxiv.org/abs/2104.07636)-style diffusion upscaler on UC Merced aerial scenes. The low-resolution image is a synthetic 4× bicubic shrink. On the class-conditioned model the land-use label is embedded beside the timestep. The held-out comparison is bicubic, SRCNN, class-conditioned SR3, and class-free SR3, all scored on the same 128 center crop of the 311 test images.

The results table is [`dataset/results/step6/phase1.md`](dataset/results/step6/phase1.md). Per-script notes are in [RUNNING.md](RUNNING.md). The week-by-week schedule is [docs/schedule.md](docs/schedule.md).

## Setup

From the repository root:

```
cd dataset
pip install -r requirements-step2.txt
```

That installs NumPy, Matplotlib, Pillow, scikit-image, PyTorch, torchvision, and lpips. Pillow is pinned to 9.1 or newer. The other versions are left open. The machine that wrote the tracked test scores used Python 3.13.1, NumPy 2.5.1, Pillow 11.2.1, scikit-image 0.26.0, PyTorch 2.15.0, and lpips 0.1.4. The ResNet-18 probe on this checkout used torchvision 0.29.2 with that PyTorch build.

Every command below assumes the shell is still in `dataset/`.

## Data

```
python prepare_ucmerced.py
```

The script downloads UC Merced into `ucmerced/`, keeps the 256×256 images, drops the other 44, and writes `split.json` with seed 612. The split already in the repo is 1,434 train, 311 validation, and 311 test images across 21 classes. `ucmerced/` is gitignored. If the images are already extracted and the zip hash matches, the download is skipped and the same seed writes the same lists.

## Checkpoints

Scoring needs three weight files in `dataset/checkpoints/`. They are gitignored. Each SR3 file is about 287 MB.

| File | What it is |
| --- | --- |
| `srcnn_best.pt` | SRCNN baseline, kept for the best validation PSNR |
| `sr3_residual.pt` | Class-conditioned residual SR3. 20 epochs, 128 crop, U-Net base 64, 200 diffusion steps, EMA weights |
| `sr3_residual_noclass.pt` | The same training setup with the land-use embedding left out |

The reported SR3 checkpoints were trained on a laptop NVIDIA GeForce RTX 4060. The saved metric files, `phase1.md`, and the panel can be read without these weights.

## Reproduce the reported results

After the data and the three checkpoints are in place:

```
python reproduce_phase1.py
```

That scores bicubic, SRCNN, and both SR3 checkpoints on the 128 center crop of the test split, trains the custom land-use classifier and the ResNet-18 probe, and checks the new means and classifier counts against the tracked JSON in `results/step6/`. It exits with an error if a PSNR, SSIM, or LPIPS mean moves by more than 0.0001, or if a classifier count changes. It does not retrain the super-resolution models. Sampling uses CUDA when it is available.

A from-scratch rerun trains SRCNN and both residual SR3 models first, then runs the same check:

```
python reproduce_phase1.py --train
```

That path is the long one. It needs a GPU. The reported SR3 run used a laptop RTX 4060, and a new training run can fail the check if the test scores move.
