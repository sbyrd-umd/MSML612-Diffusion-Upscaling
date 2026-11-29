# evaluate_sr3.py

`evaluate_sr3.py` scores a saved SR3 checkpoint on a split. PSNR and SSIM come from `metrics.py`, the same functions as the bicubic and SRCNN scores. LPIPS (AlexNet) is computed here and stored on the same row. Sampling is seeded DDIM through `SR3.sample`, described in [sr3.md](sr3.md).

The Phase 1 test scores, one 50-step draw per image, seed 612:

```
python evaluate_sr3.py --split-name test --checkpoint checkpoints/sr3_residual.pt --results-dir results/step6 --name sr3 --ddim-steps 50
python evaluate_sr3.py --split-name test --checkpoint checkpoints/sr3_residual_noclass.pt --results-dir results/step6 --name sr3_noclass --ddim-steps 50
```

The script builds an empty `SR3` from the checkpoint fields (`steps`, `base`, `num_classes`, `use_class`, `residual`) and loads `ema_state_dict` when that key is present, which it is for anything `train_sr3.py` saved. `model_state_dict` in those files is the same EMA copy. A checkpoint with no `"crop"` key is rejected, because a cropped training run has to be scored at the crop it was trained on.

Condition and target are center-cropped to that crop before sampling. The 128 checkpoints therefore score a 128 window, the center of the 256 bicubic image, which is the window in the Phase 1 table. The JSON field `comparable_to_full_frame_baselines` is true when the scored side length equals the training crop, and on these checkpoints that is the case. Read the flag as "same window as this training run," and compare those numbers with bicubic and SRCNN scored at `--crop 128`. The full-frame validation numbers in `results/step2/` are a different window.

`--samples` defaults to 1 and is passed through to `SR3.sample`. The command below is the other mode. Eight independent draws are averaged on the eight validation images the trainer uses, and the script always writes strips for that run:

```
python evaluate_sr3.py --probe --checkpoint checkpoints/sr3_residual.pt --results-dir results/residual-sampling --name avg8 --ddim-steps 50 --samples 8
```

`--probe` forces the validation split and ignores `--split-name`. The tracked mean of those eight averaged draws is 27.87 dB PSNR, 0.740 SSIM, and 0.257 LPIPS. The Phase 1 table is a separate measurement, one draw on all 311 test images.

`--limit N` scores only the first N images and skips the per-image PNGs. A full test run (`--split-name test` and no `--limit`) writes every prediction to `{name}_predictions/<class>/<stem>.png` under the results directory. `step6_report.py` reads those PNGs on a later pass, once sampling is finished. Comparison strips, bicubic beside the sample beside the ground truth, are written every `--save-every` images (default 16) into `{name}_samples/`. Probe strips are named by class and always saved.

Each run also writes `{name}_{split}_metrics.json` and `{name}_{split}_per_image.csv`. The JSON records the split, image count, whether the class embedding was on, the residual flag, the DDIM step count, the number of averaged draws, the training crop, the score size, the LPIPS network, which weight key was loaded, the training step count, the seed, and the checkpoint path. The metric block is the mean and population spread from `summarize_metrics`.

The random seed is set to 612 before sampling, unless you pass another `--seed`. Two runs with the same checkpoint, step count, sample count, and seed should match. The first LPIPS call downloads AlexNet weights if they are not cached.
