# UC Merced download

`prepare_ucmerced.py` downloads the dataset, drops images that are not 256×256, and writes the train, validation, and test lists.

From this folder:

```
pip install pillow
python prepare_ucmerced.py
```

## What the script does

1. Downloads `UCMerced_LandUse.zip` into `ucmerced/` unless that file is already there and its SHA-256 matches. SHA-256 is a fingerprint of the file bytes. The expected fingerprint is the constant `SHA256` in the script. A partial download will not match, and the script deletes it instead of splitting a broken zip.
2. Unzips the archive. Each land-use class is a folder of `.tif` images. TIFF is the format UC Merced was published in.
3. Keeps images that are exactly 256×256. The other 44 are listed under `dropped` in `split.json` and are not used.
4. Shuffles each class with seed `612`, then assigns about 70% to train, 15% to val, and 15% to test. The same seed always produces the same split.
5. Writes `split.json` in this folder. Paths in that file are relative to `ucmerced/UCMerced_LandUse/Images`.

`ucmerced/` is local image data and is gitignored. `split.json` is the split the rest of the project uses, so that file should be committed. Running the script again skips the download when the zip fingerprint matches.

## Step 2: bicubic and SRCNN baselines

Install the Step 2 dependencies in the Python environment used for this project:

```
pip install -r requirements-step2.txt
```

From this folder, score bicubic interpolation on the saved validation split:

```
python evaluate_bicubic_srcnn.py --method bicubic
```

Train the three-layer RGB SRCNN on the saved training split. The checkpoint with
the highest mean validation PSNR is saved; validation images are used only for
checkpoint selection, not gradient updates.

```
python train_srcnn.py
```

Then score the selected checkpoint on that same validation split:

```
python evaluate_bicubic_srcnn.py --method srcnn
```

Training defaults to 50 epochs, batch size 8, Adam at learning rate 0.001,
seed 612, and an automatically selected CUDA device when available (otherwise
CPU). Override these with `--epochs`, `--batch-size`, `--learning-rate`,
`--seed`, and `--device`. Run `python train_srcnn.py --help` and
`python evaluate_bicubic_srcnn.py --help` for all options.

Both evaluation commands write a JSON summary and per-image CSV under
`results/step2/`. The JSON records the fixed split, resize method, value range,
and library versions. Model checkpoints are stored under `checkpoints/`, which
is gitignored because they can be large. `metrics.py` contains the shared RGB
PSNR/SSIM implementation for reuse by later evaluation code.

After bicubic scoring, SRCNN training, and SRCNN scoring have completed, create
graphs with:

```
python plot_step2_results.py
```

This saves `validation_metric_comparison.png` (per-image PSNR/SSIM distributions
for bicubic versus SRCNN) and `srcnn_training_curves.png` (validation PSNR/SSIM
over training epochs) in `results/step2/`.

## Step 3: one batch with the land-use embedding

From this folder, run one forward and backward pass on a UC Merced training
batch with the class embedding on, then the same batch with the embedding
removed:

```
python check_step3.py
```

The script exits with an error unless the loader shapes, the 21 classes, a
finite loss, the embedding gradient, and one short DDIM sample match the Step 3
done-when line in the project README. Why this check is the step, and why the
earlier class-free scores were removed, is in
[`../explainers/step3.md`](../explainers/step3.md).

Training until the loss falls is Step 4. This check does not start that run.

## Step 4 and Step 5: two recorded runs

The repo has two class-conditioned checkpoints. They use different crops and
different trainers, so the loss curves are separate files.

### crop128-100 — the scored run

100 epochs, 128×128 crops, class embedding on, no flips or 90-degree rotations.
Trained with `train_sr3.py` on `tbulbul_branch_1`. Checkpoint `sr3_crop128.pt`.
The label is `results/sr3/sr3_run.json`.

`results/sr3/sr3_training_history.json` is the loss curve. Training loss went
from 0.145 at epoch 1 to 0.018 at epoch 100. Validation loss ended at 0.011.

`results/sr3/sr3_val_metrics.json` is one 50-step DDIM pass on all 311
validation images: 19.49 dB PSNR and 0.542 SSIM. `results/compare/` places that
pass next to the Step 2 bicubic and SRCNN tables. The same checkpoint scored
again, in the source zip and not as its own table here, averaged 19.19 dB and
0.503 SSIM. Training used 128 crops and scoring used full 256 frames, so
`comparable_to_full_frame_baselines` is false. In these files `training_steps`
is the diffusion schedule length, 200, not the epoch count.

### crop64-30 — the inspection run

30 epochs, 64×64 crops, class embedding on, with paired flips and 90-degree
rotations. Trained with `train_sr3.py` on `step4-step5`. Checkpoint
`checkpoints/sr3_best.pt`. The label is `results/step3/sr3_run.json`.

```
python train_sr3.py --epochs 30
```

That command saves `checkpoints/sr3_best.pt`, `checkpoints/sr3_last.pt`, and
`results/step3/sr3_training_history.json`. To continue it:

```
python train_sr3.py --resume checkpoints/sr3_last.pt --epochs 80
```

`results/step5/` is one validation strip for runway, storagetanks, forest,
agricultural, harbor, and parkinglot from this checkpoint. Mean PSNR on those
six images is 16.4 dB. Those strips are not the 311-image comparison.

```
python evaluate_sr3.py --one-per-class --ddim-steps 50 --results-dir results/step5
```

## Retrain

This run uses the wider U-Net (`--base 64`), min-SNR loss, and an EMA copy. The checkpoint keeps the EMA weights with the highest probe PSNR. Crop128 and crop64 checkpoints do not load into this network. The test split stays unused.

From this folder, train on full 256×256 frames. Adam is `2e-4`, gradients are clipped at `1.0`, and the class embedding stays on. Those are the defaults, written out here:

```
python train_sr3.py --base 64 --crop 256 --batch-size 2 --grad-accum 8 --epochs 100
```

That writes `checkpoints/sr3_retrain.pt`, `checkpoints/sr3_retrain_last.pt`, and the history plus probe strips under `results/retrain/`.

If a batch of 2 at 256 runs out of memory, rerun from scratch at 128 and keep the U-Net width. Resume will refuse the 256 checkpoint because the crop does not match:

```
python train_sr3.py --crop 128 --batch-size 4 --grad-accum 4
```

There is no automatic stop. After epoch 20, if the probe mean PSNR is still around 20 dB and the strips are still gray and grainy, stop that run and start a new one that diffuses the residual `(target - condition) / 2`:

```
python train_sr3.py --residual
```

`--residual` is off unless that flag is passed. Resume refuses a checkpoint whose crop, class switch, base, or residual flag disagrees with the command, so the residual run does not continue the full-image checkpoint. Point `--checkpoint` and `--results-dir` somewhere else if the first run's files should stay.

Score the validation split at the training crop. The scorer reads `crop` and `residual` from the checkpoint, center-crops when that crop is below 256, and samples the saved EMA weights with seeded 50-step DDIM. The JSON and the per-image CSV report the mean and the spread for PSNR, SSIM, and LPIPS (AlexNet). Leave `--split-name test` unset; that split waits for Step 6.

```
python evaluate_sr3.py --checkpoint checkpoints/sr3_retrain.pt --results-dir results/retrain
```

`lpips` is listed in `requirements-step2.txt`. Install that file before this score. `check_step3.py` does not import it.

At 256, the comparison is the existing full-frame bicubic result, 25.31 dB, and the SRCNN result, 26.17 dB. If the retrain used 128, rescore those baselines on the same center crop. SRCNN still runs on the full frame; the crop is applied to its output and the target:

```
python evaluate_bicubic_srcnn.py --method bicubic --crop 128
python evaluate_bicubic_srcnn.py --method srcnn --crop 128
```
