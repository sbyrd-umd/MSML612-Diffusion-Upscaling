# Step 3 — One batch, with the land-use embedding and without it

Step 3 is a training-step check. One UC Merced batch has to run a forward and a backward pass with the land-use embedding on, and the same batch has to run with that embedding removed. Full training, paired flips, and the results table are later steps. The Step 3 checkbox in the project README stays open until Sawyer, Taner, and Jude agree it is done.

## Two copies of the SR3 code

**What we found.** The repo had two SR3 implementations. The later scripts, which had been living in `drive_dataset/`, match Figure 1 in the proposal: the loader returns the 64×64 input, the 256×256 bicubic condition, the 256×256 target, and a class index (21 land-use classes), and the class embedding is added to the timestep embedding. The scripts that actually ran were the earlier copies in `dataset/`. That `sr3.py` took only the bicubic image and the noisy target. Its `sample()` walked all 200 training steps and added a fresh bit of noise on every step except the last. `train_sr3.py` trained that model from pairs that had no class index.

**Why it matters.** The README done-when line requires the embedding on and then off. The proposal’s Figure 1 includes the class and the timestep in the noise prediction. An interim report that puts a class-free checkpoint next to “SR3 with a land-use embedding” would be describing a different model than the one that was trained.

**What changed.** There is one set of scripts, in `dataset/`, taken from the later copy: `sr3.py`, `ucmerced_sr3.py`, `train_sr3.py`, `check_step3.py`, and `evaluate_sr3.py`. The class embedding is added beside the timestep embedding, `--no-class` removes it, and sampling is DDIM. The second copy is gone.

## The import error hid the model we meant to train

**What we found.** `drive_dataset/check_step3.py` imported `srcnn`, and `srcnn.py` lives in `dataset/`. Running that script from `drive_dataset/` raised `ModuleNotFoundError`. The checkpoint that was scored came from the class-free scripts, which do import cleanly from `dataset/`.

**Why it matters.** A script that cannot be imported never becomes the trained model. The README is tracking the loop that runs, and the proposal is tracking the loop in Figure 1. Those were two different files. The interim report can only cite the loop that produced the checkpoint.

**What changed.** The class-conditioned scripts now sit next to `srcnn.py` in `dataset/`. The run command below is the one that imports.

## 13.62 dB is a record of the class-free run

**What we found.** `dataset/results_step3/sr3_val_metrics.json` reported validation PSNR 13.618 dB and SSIM 0.389 on all 311 validation images, with `sampling_steps` 200 and a checkpoint path under `/content/drive/MyDrive/dataset/`. On that same split, bicubic is 25.31 dB and SRCNN is 26.17 dB. Image by image, the class-free sample beat that image’s bicubic PSNR on 2 of 311 images, and it beat SRCNN on none. The saved strips were washed out, grainy, and near black.

Three separate facts keep that number out of the results table:

- The model had no land-use embedding.
- The sampler was the 200-step ancestral sampler (fresh noise on every step except the last). The README specifies DDIM in tens of steps.
- On 309 of 311 images the sample lost to bicubic, which is the “did we beat doing nothing?” floor from Step 2.

**Why it matters.** The README results table, the proposal’s Phase 1 bar, and the interim report all compare methods on the same split with the same kind of sample. A class-free ancestral sample at 13.62 dB answers a different question than bicubic at 25.31 dB or SRCNN at 26.17 dB. Putting them in one row would read as “diffusion lost by 12 dB,” which is a claim about the wrong model and the wrong sampler.

**What changed.** `dataset/results_step3/` is removed: the JSON, the per-image CSV, and the eight sample strips. The 13.62 dB figure stays in this note so the group can see what the class-free run did. It is no longer a result file anyone can paste into the report.

## A 64 crop scored at 256 has to be labeled

**What we found.** Both trainers defaulted to a 64×64 crop. Both scorers measured the full 256×256 image. The JSON did not record the crop, so a later reader cannot tell whether 13.62 dB was even computed on the same pixels as the bicubic number. Bicubic and SRCNN in Step 2 are full-frame scores.

The validation loss had the same gap. Training loss was computed on a random 64 crop. A validation loss on the full 256 frame is a different quantity, so a plot of the two cannot show whether training is working.

**Why it matters.** The README says that if the crop shrinks, bicubic and SRCNN get rescored on that crop before they go in the table. The proposal’s comparison only holds when every method is scored on the same pixels. The interim report needs `train_crop` and `score_size` written down, or a reader will treat a crop score as a full-frame score.

**What changed.** `train_sr3.py` applies the same crop to the validation loss as to training. The checkpoint stores `crop`, `use_class`, `num_classes`, `steps`, `base`, and `seed`. `evaluate_sr3.py` writes `class_embedding`, the DDIM `sampling_steps`, `train_crop`, and `score_size`. When the score size differs from the training crop, the JSON sets `comparable_to_full_frame_baselines` to false and the script prints that the metrics are not comparable to the full-frame baselines.

## The test split stays unused until Step 6

**What we found.** The old evaluation defaulted to the validation split and would also score `test` with no warning. Step 6 is the first time the held-out test split is scored.

**Why it matters.** The README reserves the test split for the Phase 1 table. The proposal’s held-out claim depends on those images staying out of training, checkpoint selection, and early scoring. An interim number computed on test would spend the split the report is supposed to see once.

**What changed.** `evaluate_sr3.py` still defaults to `val`. Passing `--split-name test` prints that the test split is reserved for step 6.

## What this fix leaves for later steps

This change makes the Step 3 check runnable and removes the class-free scores. It leaves the rest of the schedule where the README already put it:

- Paired flips and 90-degree rotations are Step 4. Those transforms have to hit the condition and the target together.
- Training until the noise-prediction loss falls is Step 4. This fix does not start the 100-epoch run.
- Held-out metrics and the side-by-side panel are Step 6.

The Step 3 checkbox stays open until the group agrees. The evidence for that conversation is `python check_step3.py` from `dataset/`, documented in `dataset/README.md`. The script exits with an error unless the batch shapes are `(3, 64, 64)`, `(3, 256, 256)`, and `(3, 256, 256)`, there are 21 classes, the loss is finite, the backward pass produces gradients, the embedding gradient exists only when the switch is on, a label change affects the noise prediction only when the switch is on, and one DDIM sample returns the condition’s shape.
