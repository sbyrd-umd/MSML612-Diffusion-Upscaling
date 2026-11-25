# train_srcnn.py

Taner Bulbul's `train_srcnn.py` trains the SRCNN baseline on the training split and keeps the checkpoint with the highest validation PSNR. From `dataset/`:

```
python train_srcnn.py
```

Defaults are 50 epochs, batch size 8, Adam at learning rate 0.001, and seed 612. Pass `--device cpu` or `--device cuda` if you want to override the automatic choice. The loader is `UCMercedPairs`, so each batch is a full 256x256 bicubic condition and the matching original photo. There is no crop in this script, and the class label is never loaded.

Each epoch prints training mean squared error, then validation PSNR and SSIM. The validation PSNR is the mean of per-image scores from `metrics.image_metrics`, the same function used at test time. When that mean is the best so far, the script writes `checkpoints/srcnn_best.pt` with the weights, the epoch, that PSNR, the seed, the split path, and the architecture string `SRCNN RGB 9-1-5, channels 64-32`.

The per-epoch record goes to `results/step2/srcnn_training_history.json`. `checkpoints/` is gitignored, so a fresh clone needs this training run, or a copy of the `.pt` file, before an SRCNN score will start.

After bicubic and SRCNN have both been scored on the validation split, `plot_step2_results.py` reads this history and draws `results/step2/srcnn_training_curves.png`. That scoring step is covered in [evaluate_bicubic_srcnn.md](evaluate_bicubic_srcnn.md).
