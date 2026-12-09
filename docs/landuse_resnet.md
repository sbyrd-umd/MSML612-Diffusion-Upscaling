# ResNet-18 land-use probe

`train_landuse_classifier.py` fine-tunes an ImageNet ResNet-18 on the real high-resolution training photos, center-cropped to 128. Every parameter is updated. The checkpoint kept is the epoch with the highest validation accuracy. Bicubic images, generated images, and the test split are not used for training. `evaluate_landuse_classifier.py` freezes that checkpoint and scores the same 128 center crop used in the Phase 1 table.

From `dataset/`:

```
python train_landuse_classifier.py
python evaluate_landuse_classifier.py
```

Training defaults are 20 epochs, batch size 8, Adam at learning rate 0.0001, and seed 612. The weight file is `checkpoints/resnet18_landuse.pt`. That directory is gitignored. The history is `results/step6/resnet18_training_history.json`.

The tracked run selected epoch 20, with validation accuracy 92.3% (287/311). On the 311 test crops the frozen probe is right on 286 ground-truth images (92.0%), 242 bicubic images (77.8%), 257 SRCNN images (82.6%), 210 class-conditioned SR3 samples (67.5%), and 220 class-free SR3 samples (70.7%). Those counts are in `results/step6/resnet18_test.json`. The SR3 rows are the saved PNGs from `evaluate_sr3.py`, not a new sample. SRCNN is run on the full 256 frame and then cropped, matching the Phase 1 baseline.

This probe is separate from the small CNN in `step6_report.py`. The two classifiers do not share weights, and a ranking on one is not a ranking on the other.
