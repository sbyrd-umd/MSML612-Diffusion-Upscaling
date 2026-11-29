# train_sr3.py

`train_sr3.py` trains `SR3` on UC Merced and writes two checkpoints. One is the EMA weights with the best probe PSNR. The other is the latest epoch, which is the file you resume from. The network, the loss, and the sampler are in [sr3.md](sr3.md), and the four-tensor loader is in [ucmerced_sr3.md](ucmerced_sr3.md).

The class-conditioned run that Phase 1 scores:

```
python train_sr3.py --residual --crop 128 --epochs 20 --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual
```

That command leaves the other defaults in place: U-Net base 64, 200 noise steps, batch size 2, gradient accumulation 8, Adam at learning rate 0.0002, and seed 612. The class embedding is on unless you pass `--no-class`. `--epochs` is the final epoch number. A checkpoint already at epoch 20 stops if you pass 20 again, and continuing the run means passing a larger number.

## What one training step does

The loader yields the 64x64 input, the 256 bicubic condition, the sharp target, and the class index, and the training step uses the last three. When `--crop` is below 256, `crop_pair` takes a window of that size from the condition and the target together. Training draws a new window for every image in the batch. Validation loss uses the center window, so that number stays on the same pixels every epoch.

`augment_pair` then flips left-right with probability one half, and rotates by 0, 90, 180, or 270 degrees. The same flip and the same rotation hit the condition and the target, so the pair stays aligned, and the validation pass skips the augmentation.

Condition and target are scaled from [0, 1] to [-1, 1], and `SR3.loss` does the noising and the min-SNR weighted error. The loss is divided by `--grad-accum` before `backward`. An optimizer step runs every 8 batches, or on the last batch of the epoch. If that last group is shorter than 8, the gradients are rescaled so the step is the mean of the batches that were actually in the group. Gradients are clipped to a global norm of 1.

## EMA, probe, and the files on disk

After every optimizer step an exponential moving average of the weights is updated. The decay is 0.999, except on the early steps, where `(1 + step) / (10 + step)` is smaller than 0.999 and is used instead, so the average can leave its random initialization. The EMA copy is the one that gets sampled and the one stored for scoring.

Every 5 epochs the script reseeds to 612, runs a 50-step DDIM sample of the EMA weights on eight validation images, and restores the previous random state so the probe does not change the training noise. The eight images are the first validation path of beach, forest, harbor, runway, agricultural, parkinglot, storagetanks, and baseballdiamond, center-cropped to the training size. The score is the mean PSNR of those eight. Strips (bicubic, sample, ground truth) go to `results/residual/probes/epoch_XXX/`.

`checkpoints/sr3_residual.pt` is overwritten when that probe PSNR is finite and strictly better than any probe so far. `model_state_dict` in the file is the EMA copy, which is what `evaluate_sr3.py` loads. `online_state_dict` is the raw training weights, and `ema_state_dict` matches the EMA copy. The optimizer state, epoch, crop, base, residual flag, class flag, and seed are in the same file. `checkpoints/sr3_residual_last.pt` is written every epoch, and that is the file you pass to `--resume`:

```
python train_sr3.py --residual --crop 128 --epochs 40 --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual --resume checkpoints/sr3_residual_last.pt
```

Resume refuses a checkpoint whose class flag, crop, base, or residual setting disagrees with the new command. It reloads the online weights, the EMA, and the optimizer, keeps history rows up through the saved epoch, and continues the record in `results/residual/sr3_training_history.json`.

On the tracked class-conditioned history the probe PSNR rose at epochs 5, 10, 15, and 20, and epoch 20 is 24.68 dB. That is the best probe in the file, so `sr3_residual.pt` from that run is the epoch-20 EMA. The class-free history in `results/residual-noclass/` also peaks at epoch 20.

## The class-free run

```
python train_sr3.py --residual --no-class --crop 128 --base 64 --epochs 20 --checkpoint checkpoints/sr3_residual_noclass.pt --results-dir results/residual-noclass
```

Same residual recipe, with the land-use embedding left out of `forward`, and with a new checkpoint path. Pointing `--resume` at `checkpoints/sr3_residual.pt` fails the class-flag check, which keeps the ablation from loading the conditioned weights.

## check_step3.py

`check_step3.py` is the short test from Step 3 of the schedule. Run it before a long job if you want to know the conditioning path is wired:

```
python check_step3.py
```

It loads four training images, checks the tensor shapes `(3, 64, 64)`, `(3, 256, 256)`, `(3, 256, 256)` and the 21 class names, then builds `SR3` twice at base 32 with 200 steps. The scored models use base 64, so treat this run as a check that the class path is wired, and judge image quality from the trained checkpoint. With the embedding on, swapping every label has to change the noise prediction and the embedding has to get a gradient. With the embedding off, the same swap has to leave the prediction unchanged and the embedding has to get no gradient. The loss has to be finite, the backward pass has to produce a nonzero gradient, and one 10-step DDIM sample has to come back with the condition's shape. Any of those failing exits with a message. A clean run prints `step 3 check passed`.
