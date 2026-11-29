# evaluate_bicubic_srcnn.py

Taner Bulbul's `evaluate_bicubic_srcnn.py` scores bicubic upsampling or a trained SRCNN on one split, and writes a JSON summary plus a per-image CSV of PSNR, SSIM, and LPIPS. `plot_step2_results.py` is the follow-up that draws the Step 2 figures from those files.

The Step 2 comparison is the full 256 frame on the validation split:

```
python evaluate_bicubic_srcnn.py --method bicubic
python evaluate_bicubic_srcnn.py --method srcnn
```

Output goes to `results/step2/` with `validation` in the filename, which is the name `plot_step2_results.py` looks up. On that split the tracked means are bicubic 25.31 dB PSNR and 0.686 SSIM, and SRCNN 26.17 dB and 0.727 SSIM, with the spreads written up in [dataset/README.md](../dataset/README.md).

Phase 1 uses the same script on a smaller window. The test split, center-cropped to 128:

```
python evaluate_bicubic_srcnn.py --method bicubic --crop 128 --split-name test
python evaluate_bicubic_srcnn.py --method srcnn --crop 128 --split-name test
```

`--split-name test` writes `results/step6/` and puts `test` in the filenames. `--crop` defaults to 256, which scores the full frame, and those 256 validation numbers belong in their own table beside the other full-frame scores. The 128 test numbers belong in the Phase 1 table.

For each image the script loads the original, builds the 64-then-256 bicubic pair from `srcnn.make_bicubic_pair`, and uses the 256 bicubic image as the prediction when `--method bicubic`. When `--method srcnn` it loads `checkpoints/srcnn_best.pt`, runs the network on that full 256 bicubic image, and clips the output to [0, 1]. A crop is applied after the prediction, to the prediction and the target together, while the network itself still receives the full frame. That lines up with the diffusion scores, which sample the center 128 of the same bicubic image, as described in [evaluate_sr3.md](evaluate_sr3.md).

LPIPS comes from AlexNet in the `lpips` package, and the inputs are scaled to [-1, 1] before the distance is computed. The first call downloads those AlexNet weights if they are not already cached. A missing `lpips` install exits and points at `requirements-step2.txt`. The JSON summary also stores the Python, NumPy, Pillow, scikit-image, PyTorch, and lpips versions from the machine that ran the script. `phase1.md` copies the test-split versions into its setup section.

`plot_step2_results.py` reads `bicubic_validation_per_image.csv`, `srcnn_validation_per_image.csv`, and `srcnn_training_history.json` from `results/step2/`. It stops if the two CSVs list different images. The box plot is `validation_metric_comparison.png`, and the training curves, with a band of one standard deviation across validation images, are `srcnn_training_curves.png`.
