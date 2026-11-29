# step6_report.py

`step6_report.py` trains the frozen land-use classifier, draws the side-by-side panel, and writes `results/step6/phase1.md` from the PNGs that `evaluate_sr3.py` already saved. From `dataset/`, after the four test scores in [RUNNING.md](../RUNNING.md):

```
python step6_report.py
```

## What has to be on disk first

The script reads four pairs of files from `results/step6/`: `bicubic_test`, `srcnn_test`, `sr3_test`, and `sr3_noclass_test`, each as a per-image CSV and a metrics JSON. It runs `summarize_metrics` on each CSV and exits if a mean or a spread disagrees with the JSON, or if the four CSVs list different images or a different order. The two SR3 JSON files have to agree on sample count, DDIM steps, seed, and training step count.

Every test path needs a PNG in `results/step6/sr3_predictions/` and in `results/step6/sr3_noclass_predictions/`. The SR3 checkpoint paths stored inside the JSON files have to load, because the script rebuilds each U-Net and counts parameters. The UC Merced images need to be on disk, and the panel's SRCNN column needs `checkpoints/srcnn_best.pt`. Train and test have to be disjoint, both have to expose the same 21 class names in the same order, and the saved PNGs have to be 128x128. The report's `--crop` is fixed at 128 for that reason.

## The classifier

`LandUseCNN` is four 3x3 convolutions, with 32, 64, 128, and 128 channels, ReLU after each, and 2x2 max pooling after the first three. An adaptive average pool reduces the map to 4x4, and a linear layer maps `128 * 4 * 4` units to 21 classes. `phase1.md` records 283,861 parameters for that network.

Training uses only the real high-resolution training photos, center-cropped to 128. Bicubic images, generated images, and the test split are held out of that training set. The default run is 20 epochs of cross-entropy, Adam at learning rate 0.001, batch size 32, and seed 612. After the last epoch every parameter is frozen, and top-1 accuracy is counted on four versions of the test crop: the true photo, the bicubic upsample, the class-conditioned sample, and the class-free sample. Class indexes are the sorted folder names from `UCMercedTriples`, shared with the diffusion models.

Each run trains a new classifier from the seed and keeps the weights in memory only. The accuracies printed in the tracked `phase1.md` are from the CPU run described in that file's setup section. On the 311 test crops that run got 172 correct on the true photos (55.3%), 125 on bicubic (40.2%), 169 on the class-conditioned samples (54.3%), and 163 on the class-free samples (52.4%). Training accuracy on the real crops was 75.7%. Ground truth on this crop is the ceiling for the probe, since the classifier never saw the test photos.

## The panel and the write-up

`panel.png` has three rows and five columns. The rows are the first test-split path of runway, storagetanks, and baseballdiamond, which in the tracked split are `runway/runway81.tif`, `storagetanks/storagetanks70.tif`, and `baseballdiamond/baseballdiamond12.tif`. A different `split.json` would pick different files, because "first" means first in the shuffled test list. Columns from left to right are the low-resolution input, bicubic, SRCNN, one class-conditioned sample, and the ground truth.

The low-resolution cell is the center of the 64x64 input. The 64x64 image covers the full 256 frame, so the center 128 of the frame is the center 32 of that 64x64 image, and the script nearest-neighbor resizes that 32x32 patch to 128 so each input pixel stays a 4x4 block. `check_low_res_alignment` paints two pixels in a fake 64x64 image and checks that they land on the corners of the 128 cell. That check runs at the start of `main`.

SRCNN in the panel is the full-frame network followed by a center crop, matching `evaluate_bicubic_srcnn.py --crop 128`, and the diffusion cell is the saved PNG.

`render_phase1` writes the markdown from the summaries and the classifier counts. The opening sentence says whether the class-conditioned scores meet the Phase 1 bar. The code treats the bar as three checks: LPIPS below bicubic, classifier accuracy above bicubic, and PSNR within 1 dB of SRCNN (`PSNR_CLOSE_DB`). The tracked write-up meets the first two and misses the third. PSNR there is 23.05 dB for the class-conditioned samples and 25.91 dB for SRCNN. The script also writes `results/step6/classifier_test.json` with the accuracies, the seed, the panel filenames, and the device string.
