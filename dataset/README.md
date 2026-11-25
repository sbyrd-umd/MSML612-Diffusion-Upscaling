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

For a complete, fresh Colab run through Step 6 with matching full-frame SR3
training and evaluation, see [COLAB_STEPS_2_6.md](COLAB_STEPS_2_6.md).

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

To compare DDIM sampling step counts on the same validation split, from this
folder run:

```
python evaluate_sr3_imp.py --checkpoint checkpoints/sr3_best.pt --ddim-steps 50 100 200
```

This reuses `evaluate_sr3.py`, resets the same sampling seed for each run, and
writes separate per-image scores, summaries, and sample strips under
`results/sr3_sampling/ddim_<steps>/`, plus a combined
`results/sr3_sampling/sampling_comparison_val.json`. A run with the same output
directory and step count overwrites its previous files. Use `--results-dir` to
keep checkpoint experiments separate and `--limit` for a quick smoke test; the
full validation split is the default. Step counts cannot exceed the checkpoint's
diffusion schedule length. The default checkpoint path is `sr3_best.pt`, not
the recorded crop128-100 checkpoint; use the latter's path if it is available.

To track exponential moving average (EMA) weights during training, opt in with
`--ema-decay` (for example, `0.999`). EMA is updated after each optimizer step
and saved alongside the original weights in both best and last checkpoints.
The best checkpoint is still selected using the original model's validation
noise loss, not an EMA validation score. For example, to start EMA tracking
when resuming a checkpoint without EMA:

```
python train_sr3.py --resume checkpoints/sr3_best.pt --epochs 100 --crop 64 --ema-decay 0.999 --checkpoint checkpoints/ema/sr3_best.pt --results-dir results/ema
```

EMA starts from that checkpoint's model weights; earlier EMA history cannot be
recovered. Resuming an EMA checkpoint requires the same `--ema-decay` and
restores its averages. As with other resumes, the optimizer state is not
restored. Use separate output paths to preserve previous runs.

Evaluate the saved averages with `--use-ema` on either `evaluate_sr3.py` or
`evaluate_sr3_imp.py`. Without that flag, evaluation uses the original weights.
Use separate results directories for EMA and original weights so their files
do not overwrite one another.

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

## Step 6: PSNR, SSIM, and LPIPS

Install the Step 6 dependencies with `python -m pip install -r requirements-step6.txt`.
The optional `--lpips` flag computes pretrained AlexNet LPIPS on the same
predictions as PSNR and SSIM; lower LPIPS is better. The first run may download
the pretrained network weights. JSON summaries include the mean and population
standard deviation, the LPIPS network and package version; CSVs include each
image's score.

Choose the SR3 checkpoint, EMA setting, and DDIM steps using validation data
before evaluating the held-out test split. `--lpips` also works with
`evaluate_sr3_imp.py` for validation sweeps. For example, after selecting the
last EMA checkpoint and 50 steps, run from this folder:

```
python evaluate_bicubic_srcnn.py --method bicubic --split-name test --lpips --results-dir results/test_metrics
python evaluate_bicubic_srcnn.py --method srcnn --split-name test --lpips --results-dir results/test_metrics
python evaluate_sr3.py --split-name test --checkpoint checkpoints/ema/sr3_last.pt --use-ema --ddim-steps 50 --seed 612 --lpips --results-dir results/test_metrics
```

Replace the SR3 options with the settings selected on validation. Include the
SRCNN checkpoint at `checkpoints/srcnn_best.pt`. Outputs are
`bicubic_test_metrics.json`, `srcnn_test_metrics.json`,
`sr3_test_metrics.json`, and their corresponding `_per_image.csv` files.
Reusing an output directory overwrites files with the same names. Without
`--lpips`, existing validation defaults and filenames remain unchanged.

Compare the completed test results with:

```
python compare_test_results.py
```

This checks that all three CSVs cover the saved test split and match their
metric summaries, prints mean/std and paired per-image win counts, and writes
`results/test_metrics/comparison_test_summary.json`. LPIPS wins use lower
scores; PSNR and SSIM wins use higher scores. The output is overwritten when
rerun. Use `--results-dir`, `--split`, or `--output` for other locations.
The comparison preserves the SR3 summary's crop/score-size warning.

### Frozen land-use classifier

The classifier is an ImageNet-pretrained ResNet-18 fine-tuned on original
high-resolution UC Merced training images. The first run downloads the
pretrained weights. It selects the checkpoint with the highest original-image
validation accuracy; no test images are used for training or selection.
All images are classified at 256x256 with the same ImageNet normalization.

```
python train_landuse_classifier.py --epochs 20 --device cuda
```

This writes `checkpoints/landuse_classifier.pt` and
`results/classifier/classifier_training_history.json`. Record the selected
SR3 checkpoint, EMA choice, DDIM step count, seed, and batch size before
scoring test images. To save every SR3 prediction and its metrics together:

```
python evaluate_sr3.py --split-name test --checkpoint checkpoints/ema/sr3_last.pt --use-ema --ddim-steps 50 --seed 612 --batch-size 4 --lpips --save-predictions --results-dir results/test_sr3_saved --device cuda
python evaluate_landuse_classifier.py --sr3-results-dir results/test_sr3_saved --device cuda
```

Use the SR3 settings selected on validation. `--save-predictions` stores
lossless HWC float32 `.npy` files and hashes in the per-image CSV; this uses
roughly 233 MiB for 311 full-frame images. The classifier checks the split,
CSV and prediction hashes, and per-image PSNR before scoring. It reports
original, bicubic, and SR3 top-1 accuracy in
`results/classifier/classifier_sr3_test_accuracy.json`, with per-image
predictions in `classifier_sr3_test_per_image.csv`. It freezes the selected
classifier and never trains on test images.

To include SRCNN in the same classifier comparison, use its trained checkpoint
and a separate output directory to preserve the original comparison:

```
python evaluate_landuse_classifier.py --sr3-results-dir results/test_sr3_saved --srcnn-checkpoint checkpoints/srcnn_best.pt --results-dir results/classifier_with_srcnn --device cuda
```

SRCNN is run on the same bicubic inputs, and its predictions are clipped to
`[0, 1]` as in the PSNR/SSIM evaluation. No SR3 regeneration is needed.

Previously saved comparison strips do not contain all 311 floating-point SR3
outputs. This command regenerates them and records new metrics; use the new
scores for the classifier comparison rather than assuming they are identical
to an earlier run. Existing outputs with the same names are overwritten, so
use a new results directory for each run. To evaluate the class-free model,
run SR3 with `--name sr3_noclass` in a separate directory and pass
`--sr3-name sr3_noclass` and that directory to the classifier evaluator.

### Complete the class-free ablation and Phase 1 artifacts

The class-free validation run used `checkpoints/noclass/sr3_best.pt` with
EMA and 50 DDIM steps. After selecting that configuration on validation, score
the test split and classify those exact saved predictions:

```
python evaluate_sr3.py --split-name test --checkpoint checkpoints/noclass/sr3_best.pt --use-ema --ddim-steps 50 --seed 612 --batch-size 4 --lpips --save-predictions --name sr3_noclass --results-dir results/test_sr3_noclass_saved --device cuda
python evaluate_landuse_classifier.py --sr3-results-dir results/test_sr3_noclass_saved --sr3-name sr3_noclass --results-dir results/classifier_noclass --device cuda
```

Keep the class-conditioned saved predictions, metrics, and CSV together in
`results/test_sr3_saved`, and retain its SRCNN-inclusive classifier results in
`results/classifier_with_srcnn`. The panel uses the first test image in each
of six classes, the saved class-conditioned SR3 predictions, and the same
SRCNN/bicubic preprocessing used in evaluation:

```
python create_step6_panel.py --sr3-results-dir results/test_sr3_saved --device cuda
python write_step6_table.py
```

The panel is `results/step6/five_way_panel.png` and the table is
`results/step6/results_table.md`. Both commands overwrite their output files;
use `--output` to choose another path. To choose different panel classes, pass
`--classes` followed by class names. Inspect the panel for edges changed by
SR3 and discuss the result rather than treating a visually sharp output as
proof of accuracy. The report checks test-image coverage, metric summaries,
LPIPS version, classifier results and recorded run settings. Classifier
summaries record file paths rather than hashes of their source metrics and
classifier checkpoint, so keep those files unchanged after evaluation. If
moving the results to another machine, rerun both classifier evaluations
there so the recorded paths point to the copied files. Also rerun SRCNN
metrics using the same checkpoint path used by the classifier and place the
bicubic metrics in that same new baseline directory. Use new output
directories and pass their paths to `write_step6_table.py` via
`--baseline-dir`, `--classifier-dir`, and `--noclass-classifier-dir`.

Add the table and inspected panel to the repository to satisfy the Step 6
deliverable. Note the evaluator's crop/score-size comparability warning and
the PSNR gap rather than assuming the Phase 1 target has been met.
