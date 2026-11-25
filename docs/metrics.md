# metrics.py

Taner Bulbul's `metrics.py` is the PSNR and SSIM code shared by every scored method. Bicubic, SRCNN, and SR3 all call `image_metrics` and `summarize_metrics`, so the results table is one definition of each number.

`image_metrics` takes two RGB arrays shaped `(H, W, 3)` with values in [0, 1]. It clips the prediction into that range, checks that the two shapes match, and returns `psnr` and `ssim` from scikit-image with `data_range=1.0`. SSIM is called with `channel_axis=-1`, so the three channels are scored as one color image. A wrong rank, or a channel count other than 3, raises `ValueError`.

PSNR is in decibels and rises when the pixels sit closer to the photo. SSIM rises when local structure, brightness, and contrast agree, with 1 as a perfect match, and the evaluation scripts add LPIPS beside those two using the `lpips` package with AlexNet. `summarize_metrics` averages `psnr` and `ssim`, and it averages `lpips` when the row has that key.

The spread next to each mean is the population standard deviation, NumPy's default, dividing by the number of images, and an empty list of rows raises `ValueError`. `step6_report.py` runs `summarize_metrics` again on the per-image CSVs and checks those means and spreads against the JSON files before it writes `results/step6/phase1.md`.
