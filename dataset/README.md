# UC Merced download

`prepare_ucmerced.py` downloads the dataset, drops images that are not 256×256, and writes the train, validation, and test lists.

From this folder:

```
pip install pillow
python prepare_ucmerced.py
```

## What the script does

1. Downloads `UCMerced_LandUse.zip` into `ucmerced/` unless that file is already there and its SHA-256 matches. SHA-256 is a fingerprint of the file bytes. The expected fingerprint is the constant `SHA256` in the script. A partial download will not match, and the script deletes it instead of splitting a broken zip.
2. Unzips the archive. Each land-use class is a folder of `.tif` images. TIFF is the format UC Merced was published in.
3. Keeps images that are exactly 256×256. The other 44 are listed under `dropped` in `split.json` and are not used.
4. Shuffles each class with seed `612`, then assigns about 70% to train, 15% to val, and 15% to test. The same seed always produces the same split.
5. Writes `split.json` in this folder. Paths in that file are relative to `ucmerced/UCMerced_LandUse/Images`.

`ucmerced/` is local image data and is gitignored. `split.json` is the split the rest of the project uses, so that file should be committed. Running the script again skips the download when the zip fingerprint matches.
