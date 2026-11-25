import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sr3 import SR3
from srcnn import SRCNN

ROOT = Path(__file__).resolve().parent


class Step6MetricsTest(unittest.TestCase):
    def test_test_split_and_lpips_use_same_predictions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images" / "class1"
            images.mkdir(parents=True)
            for name, seed in (("train", 1), ("val", 2), ("test", 3)):
                pixels = np.random.default_rng(seed).integers(0, 256, (256, 256, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(images / f"{name}.tif")
            split = root / "split.json"
            split.write_text(json.dumps({
                "images_dir": "images", "image_size": 256,
                **{name: [f"class1/{name}.tif"] for name in ("train", "val", "test")},
            }), encoding="utf-8")
            fake = root / "fake"
            fake.mkdir()
            (fake / "lpips.py").write_text(
                "import torch\n"
                "class LPIPS(torch.nn.Module):\n"
                "    def __init__(self, net):\n"
                "        super().__init__()\n"
                "        assert net == 'alex'\n"
                "        torch.rand(10)\n"
                "    def forward(self, a, b, normalize=False):\n"
                "        assert normalize and a.shape == b.shape and a.shape[1] == 3\n"
                "        assert a.min() >= 0 and a.max() <= 1 and b.min() >= 0 and b.max() <= 1\n"
                "        return ((a - b) ** 2).mean().reshape(1, 1, 1, 1)\n",
                encoding="utf-8",
            )
            dist = fake / "lpips-0.0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text("Name: lpips\nVersion: 0.0\n", encoding="utf-8")
            env = dict(os.environ, OMP_NUM_THREADS="1")
            env["PYTHONPATH"] = str(fake) + os.pathsep + env.get("PYTHONPATH", "")

            def run(args):
                result = subprocess.run(
                    [sys.executable, *args], env=env, text=True, capture_output=True
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            srcnn_checkpoint = root / "srcnn.pt"
            torch.save({"model_state_dict": SRCNN().state_dict()}, srcnn_checkpoint)
            for method in ("bicubic", "srcnn"):
                output = root / method
                run([
                    str(ROOT / "evaluate_bicubic_srcnn.py"), "--method", method,
                    "--split", str(split), "--split-name", "test", "--lpips",
                    "--checkpoint", str(srcnn_checkpoint), "--results-dir", str(output), "--device", "cpu",
                ])
                data = json.loads((output / f"{method}_test_metrics.json").read_text())
                self.assertEqual(data["split"], "test")
                self.assertEqual(data["lpips_network"], "alex")
                self.assertEqual(set(data["metrics"]), {"psnr", "ssim", "lpips"})
                with (output / f"{method}_test_per_image.csv").open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([row["image"] for row in rows], ["class1/test.tif"])
                self.assertGreater(float(rows[0]["lpips"]), 0)

            validation = root / "validation"
            run([
                str(ROOT / "evaluate_bicubic_srcnn.py"), "--method", "bicubic",
                "--split", str(split), "--results-dir", str(validation), "--device", "cpu",
            ])
            data = json.loads((validation / "bicubic_validation_metrics.json").read_text())
            self.assertEqual(data["split"], "val")
            self.assertEqual(set(data["metrics"]), {"psnr", "ssim"})

            model = SR3(steps=200, base=8, num_classes=1, use_class=True)
            checkpoint = root / "sr3.pt"
            torch.save({
                "model_state_dict": model.state_dict(), "steps": 200, "base": 8,
                "num_classes": 1, "use_class": True, "crop": 256,
            }, checkpoint)
            for label, extra in (("plain", []), ("lpips", ["--lpips"])):
                run([
                    str(ROOT / "evaluate_sr3.py"), "--split", str(split), "--split-name", "test",
                    "--checkpoint", str(checkpoint), "--results-dir", str(root / label),
                    "--batch-size", "1", "--ddim-steps", "2", "--device", "cpu",
                    *extra,
                ])
            plain = json.loads((root / "plain" / "sr3_test_metrics.json").read_text())
            measured = json.loads((root / "lpips" / "sr3_test_metrics.json").read_text())
            self.assertEqual(plain["metrics"]["psnr"], measured["metrics"]["psnr"])
            self.assertEqual(plain["metrics"]["ssim"], measured["metrics"]["ssim"])
            self.assertIn("lpips", measured["metrics"])
            self.assertEqual(measured["lpips_network"], "alex")
            with (root / "lpips" / "sr3_test_per_image.csv").open(newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["image"], "class1/test.tif")
            self.assertGreater(float(row["lpips"]), 0)
            sweep = root / "sweep"
            run([
                str(ROOT / "evaluate_sr3_imp.py"), "--split", str(split),
                "--checkpoint", str(checkpoint), "--results-dir", str(sweep),
                "--batch-size", "1", "--ddim-steps", "2", "--lpips", "--device", "cpu",
            ])
            sweep_summary = json.loads((sweep / "sampling_comparison_val.json").read_text())
            self.assertIn("lpips", sweep_summary[0]["metrics"])


if __name__ == "__main__":
    unittest.main()
