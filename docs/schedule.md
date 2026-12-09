# Conditional Diffusion Upscaling of Aerial and Satellite Imagery

MSML 612 class project. Team: Sawyer Byrd, Taner Bulbul, Jude.

The command that reproduces the reported results is in the [repository README](../README.md). Per-script notes are in [RUNNING.md](../RUNNING.md).

We train an [SR3](https://arxiv.org/abs/2104.07636)-style diffusion upscaler on overhead imagery. The low-resolution image is concatenated with the noisy high-resolution candidate, and a U-Net predicts the noise. On labeled aerial data the land-use class is embedded beside the timestep. Phase 1 (UC Merced, synthetic 4×) is the work we are committing to. Phase 2 (a WorldStrat subset with real Sentinel-2 inputs) starts only if those samples are stable.

The full proposal is [`MSML612_Diffusion_Upscaling_Proposal.docx.pdf`](../MSML612_Diffusion_Upscaling_Proposal.docx.pdf). This page is the working schedule.

## How to use this schedule

Work the next unchecked step. A later step starts when the previous step's **Done when** is true. Week numbers are the planned pace from the proposal (six project weeks). If a step finishes early, start the next one. Week 4 is slack for a longer run or a smaller crop.

Check a box in this file when the group agrees the step is done, and commit that change so everyone sees the same next step.

Phase 1 is Steps 1–6. Step 7 is Phase 2, and it is optional.

## Timeline

| Week | Steps | Planned outcome |
| --- | --- | --- |
| 1 | 1 | Saved class-stratified split, and bicubic pairs that look right |
| 2 | 2 | Validation PSNR and SSIM for bicubic and SRCNN |
| 3 | 3–4 | Diffusion training running, loss decreasing |
| 4 | 5 | Validation samples stable enough to score |
| 5 | 6 | Phase 1 results table and side-by-side panel |
| 6 | 7 | WorldStrat subset PSNR and SSIM, or a short write-up of what failed |

## Shared rules

These apply on every step. They keep the comparison in the proposal valid.

- Every model uses the same saved split. Train, validation, and test images do not move after Step 1.
- The main results table uses one fixed sample per test image. Report the mean and the spread. A runway and a forest fail in different ways.
- Phase 1 success looks like this: the class-conditioned model beats bicubic upsampling on LPIPS and on the frozen land-use classifier, with PSNR close to the SRCNN trained on the same split.
- If GPU memory is the limit, shrink the crop and keep the class condition and both baselines.
- Record library versions, parameter count, diffusion step count, and the hardware in the report.
- Cite Saharia et al. (2022) and the [Janspiry SR3 training loop](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement) that the code starts from.

## Steps

### Step 1 — Build the UC Merced pairs (Week 1)

- [x] Download UC Merced, drop odd-sized images, write a stratified split, and build the 4× bicubic pairs.

The download and split are in [`dataset`](../dataset/README.md).

UC Merced is a public-domain land-use set: 2,100 RGB images, 100 in each of 21 classes, at 0.3 m resolution (Yang and Newsam, 2010). Download it with TensorFlow Datasets (`uc_merced`), the Hugging Face copy `blanchon/UC_Merced`, or the [original release](http://weegee.vision.ucmerced.edu/datasets/landuse.html).

Guidelines:

- Keep images that are 256×256. Drop the 44 images with any other size.
- Split by class, about 70% train, 15% validation, and 15% test. Write the split to a file that lives with the code.
- For each kept image, bicubic-downsample to 64×64. That 64×64 image is the model input. The same image resized back to 256×256 is the condition. The original 256×256 image is the target.
- Open a sample of pairs from several classes (for example runway, storage tanks, forest, and agricultural) and confirm the downsample did not shift or crop the scene.
- Leave flip and 90-degree rotation for the training loader in Step 4. The saved pairs stay un-augmented.

**Done when:** the split file is saved with the code, and a visual check of the pairs looks right.

### Step 2 — Score bicubic and train SRCNN (Week 2)

- [x] Train the SRCNN baseline and score bicubic upsampling on the same validation split.

The SRCNN baseline is the three-layer network from Dong et al. (2016), trained on the pairs from Step 1. WorldStrat uses that architecture, so a later satellite comparison stays direct.

The training and scoring commands are in [`dataset/README.md`](../dataset/README.md).

Guidelines:

- Upscale the validation inputs with bicubic interpolation and record PSNR and SSIM against the true 256×256 images.
- Train SRCNN on the training pairs only. Use the validation split to pick the checkpoint.
- Keep the Step 1 split fixed. A baseline trained on a different split cannot go in the results table.
- Save the metric script. Step 6 reuses it for the diffusion samples.

**Done when:** validation PSNR and SSIM are written down for both bicubic and SRCNN.

### Step 3 — Stand up the SR3 training loop (Week 3)

- [x] Adapt the public SR3 loop so it loads our pairs and accepts a land-use embedding.

Start from the Janspiry (2021) training loop. Keep the forward noising process, the U-Net, concatenation of the upsampled low-resolution image, and the noise-prediction loss. Implement this in PyTorch.

Guidelines:

- The data loader yields the Step 1 triple: 64×64 input, 256×256 bicubic condition, and 256×256 target, plus the class index.
- Embed the land-use label and add that embedding beside the timestep embedding. The class is also provided at inference.
- Keep a switch that removes the embedding. Step 6 trains a second model with it off.
- Leave the U-Net small. Plan on a few hundred diffusion steps for training. Test-time sampling uses DDIM in tens of steps (Song, Meng, and Ermon, 2021).
- Confirm one training step matches Figure 1 in the proposal: condition from the bicubic upsample, noise prediction from the corrupted high-resolution image, class, and timestep.

**Done when:** one forward and backward pass runs on a UC Merced batch with the class embedding on, and the same batch runs with the embedding removed.

### Step 4 — Train the class-conditioned model (Week 3)

- [x] Train on UC Merced with the land-use embedding on.

Guidelines:

- Training crops may be flipped and rotated by 90 degrees. Those transforms apply to the condition and the target together, so the pair stays aligned.
- Watch the noise-prediction loss. A loss that does not trend down is a reason to stop and fix the loader or the conditioning path before spending the Week 4 budget.
- Sample a few validation images with DDIM once the loss is moving, just to see that outputs are images. Formal scoring waits for Step 6.
- Keep the class-free model untrained until Step 6, unless GPU time is sitting idle after this run is healthy.

**Done when:** training runs and the loss is decreasing.

### Step 5 — Finish training and inspect samples (Week 4)

- [x] Continue training until validation samples are stable enough to score.

This week is the buffer. Use it for a longer run, or for a smaller crop if the U-Net does not fit in GPU memory.

Guidelines:

- If you shrink the crop, keep the class condition, the bicubic baseline, and the SRCNN baseline. Rescore bicubic and SRCNN on the new crop so the table still compares models on the same pixels.
- Inspect validation samples across several land-use classes. Look for edges that drift away from the low-resolution input, and for texture that ignores the class (a runway filled like a forest).
- Save the checkpoint you intend to score, the seed, and the DDIM step count. Step 6 uses one fixed sample per test image, so this choice should be written down before scoring starts.

**Done when:** samples are stable enough to score, and the checkpoint plus sampling settings are recorded.

The checkpoint to score is the residual run. Details are in [`dataset/README.md`](../dataset/README.md).

20 epochs, 128×128 crops, class embedding on, U-Net base 64, min-SNR loss, EMA weights. The diffused target is `(target - condition) / 2`. Checkpoint `dataset/checkpoints/sr3_residual.pt`. Loss curve: `dataset/results/residual/sr3_training_history.json`. One 50-step draw on the eight probe images was 24.68 dB. Averaging eight draws on those same crops was 27.87 dB PSNR, 0.740 SSIM, and 0.257 LPIPS. Bicubic on those crops was 28.06 dB and 0.755 SSIM. Strips: `dataset/results/residual-sampling/avg8_samples/`. The test split is scored in Step 6.

### Step 6 — Phase 1 evaluation (Week 5)

- [x] Run held-out metrics, the class-embedding ablation, and the side-by-side panel.

Scores use the held-out test split from Step 1.

Guidelines:

- Report PSNR, SSIM, and LPIPS (Zhang et al., 2018) for bicubic, SRCNN, and the diffusion sample. Include the mean and the spread.
- Generate one fixed sample per test image for the main table. Extra samples can be discussed separately, and they stay out of that table.
- Train a land-use classifier only on the real high-resolution training images, then freeze it. Compare its top-1 accuracy on the true test image, the bicubic upsample, and our output.
- Train the second model with the class embedding removed, and run the same classifier check. That is the ablation that shows what the extra input changes.
- Build a side-by-side panel for a few classes: low-resolution input, bicubic, SRCNN, diffusion sample, and ground truth.
- Read the panel for a sharp sample that moves edges already visible in the low-resolution input. PSNR is the number that catches that failure mode.
- Compare against the Phase 1 bar: better than bicubic on LPIPS and on the classifier, with PSNR close to SRCNN.

**Done when:** the Phase 1 results table and the side-by-side panel are in the repo.

The test table, classifier accuracies, and panel are in [`dataset/results/step6/phase1.md`](../dataset/results/step6/phase1.md). Commands are in [`dataset/README.md`](../dataset/README.md).

### Step 7 — WorldStrat fine-tune, or the write-up (Week 6)

- [ ] If Phase 1 samples are stable, fine-tune on a WorldStrat subset. If they are not, write up the failure and the Phase 1 results.

Phase 2 swaps the known bicubic downsample for a real Sentinel-2 image. That input includes blur, misregistration, and a different spectral response. The scale factor is about 6.7× (1.5 m SPOT paired with 10 m Sentinel-2).

Guidelines if Phase 1 holds:

- Use the authors' train, validation, and test split. Imagery is on [Zenodo](https://zenodo.org/records/6810792). Use the [WorldStrat toolbox](https://github.com/worldstrat/worldstrat) only to read tiles.
- Fine-tune on a geographic subset that fits on one GPU, resampled to the Phase 1 input size.
- Score PSNR and SSIM on that test subset. Place the numbers next to the published SRCNN and HighRes-net results, and mark them as a subset result if you do not train on the full set.
- Leave multi-frame stacking for later. WorldStrat's multi-frame SRCNN waits until the single-image model works.
- Airbus high-resolution imagery is CC BY-NC 4.0, which covers this course project. Sentinel-2 imagery and the split files are CC BY 4.0.

Guidelines if Phase 1 does not hold:

- Write what failed: unstable samples, edges that moved, a class embedding that did not change the classifier result, or a memory limit that forced a crop too small to judge.
- Include the Phase 1 table and panel with that account. A finished Phase 1 report is the committed deliverable.

**Done when:** subset PSNR and SSIM are reported, or the repo contains a short account of what failed together with the Phase 1 results.
