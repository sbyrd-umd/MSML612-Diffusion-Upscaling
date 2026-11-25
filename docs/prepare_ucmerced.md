# prepare_ucmerced.py

Sawyer Byrd's `prepare_ucmerced.py` downloads UC Merced, drops images that are not 256x256, and writes `split.json`. From `dataset/`:

```
python prepare_ucmerced.py
```

The zip comes from the Hugging Face copy of the torchgeo UC Merced release, about 317 MB, and lands at `ucmerced/UCMerced_LandUse.zip`. Before the script trusts that file it checks SHA-256 against `06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb`, deletes a mismatch, and exits. A zip already on disk that matches the hash is left alone, and if `ucmerced/UCMerced_LandUse/Images` is already present the extract is skipped.

UC Merced is 21 land-use classes, 100 images each, from Yang and Newsam (2010). The script walks those class folders for `.tif` files, keeps a file only when Pillow reports exactly 256x256, and prints every path it drops. The tracked `split.json` lists those 44 paths under `"dropped"`.

Inside each class the filenames are sorted, then shuffled with `random.Random(612)`, the seed stored in the split. Validation and test each take `round(0.15 * n)` images, train keeps the rest, and a class that would be left with an empty piece aborts the script. Classes run in sorted folder-name order, so the random stream stays the same whenever you rerun the script on the same files.

Paths in `split.json` are relative to the Images folder and use forward slashes, as in `runway/runway81.tif`. The file also stores the seed, `"image_size": 256`, and `"images_dir"`. Later scripts refuse a split whose image size is not 256.

The tracked split has 1,434 training images, 311 validation images, and 311 test images, with all 21 classes in each piece. Training counts run from 62 to 70 images per class, and validation and test run from 14 to 15, because the 44 dropped files were not spread evenly across classes.

`srcnn.py` builds the low-resolution pair in memory from the 256x256 photos this script kept, whenever a loader asks for an image. `ucmerced/` is gitignored and `split.json` is tracked, and every training and scoring script reads that one file, so leave the lists as this script wrote them. Editing them afterward would put bicubic, SRCNN, and the diffusion models on different images.
