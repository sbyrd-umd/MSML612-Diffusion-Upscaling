# Colab: Steps 2 through 6 from scratch

This is a sequence of cells to paste into a new Google Colab notebook. It
trains new models; it does not reproduce the old crop64 or crop128 runs.
Select **Runtime > Change runtime type > GPU** before starting. Full-frame
diffusion training and evaluation are expensive and may take multiple Colab
sessions. GPU availability, memory, runtime limits, and Drive space depend on
your Colab account.

The fixed protocol below uses 256x256 targets and bicubic conditions, a
64x64 low-resolution input, and a 256x256 SR3 training crop and score size.
Both SR3 models use the same split, architecture, augmentation, training
settings, seed, EMA decay, and sampling settings; only the class embedding
differs. Batch size 1 reduces GPU memory use but is not a guarantee that a
particular GPU will fit. Do not silently switch to a smaller crop: the
existing evaluators would flag the resulting train/score size mismatch.

## 0. Package the current code on Windows

The Step 6 scripts may be uncommitted locally, so cloning GitHub alone can
omit them. In PowerShell, from the repository root, create a small source
archive from the **current working tree**:

```powershell
Compress-Archive -Path .\dataset\*.py, .\dataset\requirements-step*.txt, .\dataset\split.json -DestinationPath "$env:USERPROFILE\Downloads\msml612-colab-code.zip"
```

If that destination already exists, choose another filename; do not use an old
archive by accident. The archive excludes existing checkpoints, results, and
images. The uploaded code and saved split will be recorded with the new run.

## 1. Create a persistent run and install dependencies

Run this Colab cell and upload the zip from your Downloads folder when
prompted. This creates a *new* timestamped folder on Google Drive, so it
doesn't overwrite earlier runs.

```python
from google.colab import drive, files
from datetime import datetime
from pathlib import Path
import hashlib
import os
import sys
import zipfile

drive.mount("/content/drive")
uploads = files.upload()
if len(uploads) != 1:
    raise ValueError("Upload exactly one source zip")
name, content = next(iter(uploads.items()))
if not name.endswith(".zip"):
    raise ValueError("Expected a .zip source archive")

run_root = Path("/content/drive/MyDrive/MSML612_runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
run_root.mkdir(parents=True, exist_ok=False)
archive_path = run_root / "source.zip"
archive_path.write_bytes(content)
dataset_dir = run_root / "dataset"
dataset_dir.mkdir()
with zipfile.ZipFile(archive_path) as archive:
    names = archive.namelist()
    if any(Path(n).name != n or n in ("", ".", "..") for n in names):
        raise ValueError("Expected a flat source zip, not paths or folders")
    archive.extractall(dataset_dir)

print("Run folder:", run_root)
print("Source SHA-256:", hashlib.sha256(content).hexdigest())
os.chdir(dataset_dir)
sys.path.insert(0, str(dataset_dir))
```

Save the printed run folder: you need it to reconnect after a runtime
disconnect. Continue in a new cell:

```python
%pip install -r requirements-step6.txt
```

```python
import subprocess
import sys
import torch
from datetime import datetime
from pathlib import Path

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU found. Enable a GPU runtime and reconnect.")
print("GPU:", torch.cuda.get_device_name(0))
environment_path = Path("environment_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".txt")
environment_path.write_text(
    "Python: " + sys.version + "\n"
    + "GPU: " + torch.cuda.get_device_name(0) + "\n\n"
    + subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
    encoding="utf-8",
)
print("Environment saved:", environment_path)
```

The next cell downloads and checks the UC Merced archive, then extracts it.
It **does not regenerate** `split.json`, so all steps use the uploaded split.
AlexNet and ResNet weights will also be downloaded when first needed.

```python
import prepare_ucmerced as prep
from landuse_classifier import load_classification_split
from srcnn import load_rgb_image

prep.download()
prep.extract()
split, images_dir, classes = load_classification_split(Path("split.json"))
for partition in ("train", "val", "test"):
    if not split[partition]:
        raise ValueError(f"Empty {partition} split")
    for image_path in split[partition]:
        load_rgb_image(images_dir / image_path)
print("Classes:", len(classes))
print({part: len(split[part]) for part in ("train", "val", "test")})
```

### After a Colab disconnect

Reconnect to a GPU runtime, then run this cell with the **same printed run
folder** (do not create a new run). Re-run the dependency and GPU-check cells
above. Drive holds the source, downloaded data, checkpoints, and results.

```python
from google.colab import drive
import os
import sys
from pathlib import Path

drive.mount("/content/drive")
run_root = Path("/content/drive/MyDrive/MSML612_runs/20261125_015006")
dataset_dir = run_root / "dataset"
if not (dataset_dir / "split.json").is_file():
    raise FileNotFoundError(dataset_dir)
os.chdir(dataset_dir)
sys.path.insert(0, str(dataset_dir))
print("Working directory:", Path.cwd())
```

Run the following cells in order. A failed cell must be fixed before running the next one. Each bash cell uses `set -e` so it stops on an error. Re-running
a completed training or evaluation command overwrites its output files.

## 2. Bicubic and SRCNN baselines

```bash
%%bash
set -euo pipefail
python evaluate_bicubic_srcnn.py --method bicubic --split-name val --device cuda
python train_srcnn.py --epochs 50 --batch-size 8 --seed 612 --device cuda
python evaluate_bicubic_srcnn.py --method srcnn --split-name val --device cuda
python plot_step2_results.py
```

SRCNN saves the checkpoint with the best validation PSNR. Its trainer does
not support resuming, so an interrupted run must be restarted. If SRCNN runs
out of GPU memory, reduce its batch size and restart that training command.

## 3. Check both SR3 conditioning paths

```bash
%%bash
set -euo pipefail
python check_step3.py
```

This existing check uses a batch of four full images. If it runs out of GPU
memory, run it on CPU instead with `CUDA_VISIBLE_DEVICES="" python
check_step3.py`; this will be slower. Stop if the check fails.

## 4–5. Train and inspect class-conditioned SR3

```bash
%%bash
set -euo pipefail
python train_sr3.py --epochs 100 --batch-size 1 --crop 256 --steps 200 --base 32 --seed 612 --ema-decay 0.999 --checkpoint checkpoints/conditioned/sr3_best.pt --results-dir results/conditioned --device cuda
```

The trainer saves best and last checkpoints at the end of each epoch. If
interrupted, rerun the same command with `--resume
checkpoints/conditioned/sr3_last.pt`. `--epochs 100` means 100 total, not
100 additional epochs. Resume restores model and EMA weights and history,
but **not** optimizer or random-generator state, so it is not identical to
uninterrupted training. SRCNN and classifier training have no resume option.

Inspect six validation classes and score the full validation split using the
preselected best-validation-loss checkpoint, EMA weights, and 50 DDIM steps:

```bash
%%bash
set -euo pipefail
python evaluate_sr3.py --split-name val --checkpoint checkpoints/conditioned/sr3_best.pt --use-ema --ddim-steps 50 --batch-size 1 --seed 612 --one-per-class --results-dir results/conditioned_inspection --device cuda
python evaluate_sr3.py --split-name val --checkpoint checkpoints/conditioned/sr3_best.pt --use-ema --ddim-steps 50 --batch-size 1 --seed 612 --lpips --results-dir results/conditioned_validation --device cuda
```

Look at the strips in `results/conditioned_inspection/sr3_samples/` and the
loss history in `results/conditioned/`. If loss is not decreasing, outputs
are unstable, or GPU memory is insufficient, stop and investigate before
spending time on the test split. The best checkpoint is selected by *raw*
validation noise loss; the commands evaluate its EMA weights.

## 6. Train the ablation and classifier

The ablation uses the same SR3 settings, except `--no-class`:

```bash
%%bash
set -euo pipefail
python train_sr3.py --epochs 100 --batch-size 1 --crop 256 --steps 200 --base 32 --seed 612 --ema-decay 0.999 --no-class --checkpoint checkpoints/noclass/sr3_best.pt --results-dir results/noclass --device cuda
```

If interrupted, use the same command with `--resume
checkpoints/noclass/sr3_last.pt`; the resume limitations above also apply.
Inspect and score its validation results before test evaluation:

```bash
%%bash
set -euo pipefail
python evaluate_sr3.py --split-name val --checkpoint checkpoints/noclass/sr3_best.pt --use-ema --ddim-steps 50 --batch-size 1 --seed 612 --one-per-class --name sr3_noclass --results-dir results/noclass_inspection --device cuda
python evaluate_sr3.py --split-name val --checkpoint checkpoints/noclass/sr3_best.pt --use-ema --ddim-steps 50 --batch-size 1 --seed 612 --lpips --name sr3_noclass --results-dir results/noclass_validation --device cuda
```

Train the classifier on original training images; validation accuracy selects
its checkpoint. It is frozen for all test evaluations.

```bash
%%bash
set -euo pipefail
python train_landuse_classifier.py --epochs 20 --batch-size 8 --seed 612 --device cuda
```

Before proceeding, inspect validation outputs and decide whether the two
preselected configurations are acceptable. The test cells below use **best
checkpoints, EMA, 50 DDIM steps, seed 612, and sampling batch size 1** for
both models. If choosing different configurations, compare them on validation
first and record the choice; use the same DDIM step count and seed for both.
Do not tune the choice on the test split.

## 6. Held-out test metrics, classifier, and panel

Run the following cells only after the validation decision. These produce
one saved, lossless float32 SR3 prediction per test image and use those exact
predictions for the classifier and panel.

```bash
%%bash
set -euo pipefail
python evaluate_bicubic_srcnn.py --method bicubic --split-name test --lpips --results-dir results/test_metrics --device cuda
python evaluate_bicubic_srcnn.py --method srcnn --split-name test --lpips --results-dir results/test_metrics --device cuda
```

```bash
%%bash
set -euo pipefail
python evaluate_sr3.py --split-name test --checkpoint checkpoints/conditioned/sr3_best.pt --use-ema --ddim-steps 50 --batch-size 1 --seed 612 --lpips --save-predictions --results-dir results/test_metrics --device cuda
```

```bash
%%bash
set -euo pipefail
python evaluate_sr3.py --split-name test --checkpoint checkpoints/noclass/sr3_best.pt --use-ema --ddim-steps 50 --batch-size 1 --seed 612 --lpips --save-predictions --name sr3_noclass --results-dir results/test_sr3_noclass_saved --device cuda
```

```bash
%%bash
set -euo pipefail
python compare_test_results.py --results-dir results/test_metrics
python evaluate_landuse_classifier.py --sr3-results-dir results/test_metrics --srcnn-checkpoint checkpoints/srcnn_best.pt --results-dir results/classifier_with_srcnn --device cuda
python evaluate_landuse_classifier.py --sr3-results-dir results/test_sr3_noclass_saved --sr3-name sr3_noclass --results-dir results/classifier_noclass --device cuda
python create_step6_panel.py --sr3-results-dir results/test_metrics --device cuda
python write_step6_table.py --sr3-results-dir results/test_metrics
```

The outputs include `results/step6/five_way_panel.png`,
`results/step6/results_table.md`, and
`results/test_metrics/comparison_test_summary.json`. Check that both SR3
rows in the table report training crop 256, score size 256, and full-frame
baseline comparable `True`. Inspect the panel for misplaced edges and
unfaithful texture; sharpness alone is not evidence of accuracy.

Each saved prediction set is roughly 233 MiB for 311 images, in addition to
checkpoints, data, and other outputs. Keep the files together and unchanged:
classifier summaries record absolute paths to their source metrics and
checkpoints. See the [Step 6 documentation](README.md#step-6-psnr-ssim-and-lpips)
before moving results. Seeds and saved package versions help track a run,
but do not guarantee bit-for-bit reproducibility across GPUs or runtimes.
