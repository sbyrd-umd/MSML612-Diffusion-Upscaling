import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("write_step6_table.py")
IMAGES = ("alpha/a.tif", "beta/b.tif")


class Step6TableTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.split = self.root / "split.json"
        self.split.write_text(json.dumps({
            "images_dir": "images", "image_size": 256, "train": [], "val": [], "test": IMAGES,
        }))
        for directory in ("baseline", "sr3", "noclass", "classifier", "classifier_noclass"):
            (self.root / directory).mkdir()
        for name, directory in (("bicubic", "baseline"), ("srcnn", "baseline"),
                                ("sr3", "sr3"), ("sr3_noclass", "noclass")):
            path = self.root / directory / f"{name}_test_per_image.csv"
            saved = name.startswith("sr3")
            fields = ["image", "psnr", "ssim", "lpips"]
            if saved:
                fields += ["prediction_file", "prediction_sha256"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for image in IMAGES:
                    row = {"image": image, "psnr": 20, "ssim": 0.5, "lpips": 0.3}
                    if saved:
                        row.update(prediction_file=f"{name}_test_predictions/{image}.npy",
                                   prediction_sha256="hash")
                    writer.writerow(row)
            data = {
                "split": "test", "image_count": 2, "lpips_network": "alex",
                "metrics": {metric: {"mean": value, "std": 0} for metric, value
                            in (("psnr", 20), ("ssim", 0.5), ("lpips", 0.3))},
            }
            if saved:
                data.update({
                    "prediction_format": "npy_float32_hwc",
                    "per_image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "class_embedding": name == "sr3", "lpips_version": "0.1.4",
                    "checkpoint": f"{name}.pt", "weights": "ema", "sampling_steps": 50,
                    "seed": 612, "train_crop": 64, "score_size": 256,
                    "comparable_to_full_frame_baselines": False,
                })
            else:
                data["versions"] = {"lpips": "0.1.4"}
                if name == "srcnn":
                    data["checkpoint"] = "srcnn.pt"
            (self.root / directory / f"{name}_test_metrics.json").write_text(json.dumps(data))

        for name, result_dir, sr3_dir, methods in (
            ("sr3", "classifier", "sr3", ("original", "bicubic", "srcnn", "sr3")),
            ("sr3_noclass", "classifier_noclass", "noclass", ("original", "bicubic", "sr3")),
        ):
            prefix = self.root / result_dir / f"classifier_{name}_test"
            fields = ["image", "label"]
            for method in methods:
                fields += [f"{method}_prediction", f"{method}_correct"]
            with prefix.with_name(prefix.name + "_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for image in IMAGES:
                    label = image.split("/")[0]
                    row = {"image": image, "label": label}
                    for method in methods:
                        row.update({f"{method}_prediction": label, f"{method}_correct": "True"})
                    writer.writerow(row)
            data = {
                "split": "test", "image_count": 2, "classifier_checkpoint": "classifier.pt",
                "sr3_metrics": str(self.root / sr3_dir / f"{name}_test_metrics.json"),
                "sr3_checkpoint": f"{name}.pt", "sr3_weights": "ema",
                "sr3_sampling_steps": 50, "sr3_seed": 612,
                "methods": {method: {"correct": 2, "accuracy": 1.0} for method in methods},
            }
            if name == "sr3":
                data["srcnn_checkpoint"] = "srcnn.pt"
            prefix.with_name(prefix.name + "_accuracy.json").write_text(json.dumps(data))

    def run_table(self):
        return subprocess.run([
            sys.executable, str(SCRIPT), "--split", str(self.split),
            "--baseline-dir", str(self.root / "baseline"),
            "--sr3-results-dir", str(self.root / "sr3"),
            "--noclass-results-dir", str(self.root / "noclass"),
            "--classifier-dir", str(self.root / "classifier"),
            "--noclass-classifier-dir", str(self.root / "classifier_noclass"),
            "--output", str(self.root / "table.md"),
        ], capture_output=True, text=True)

    def test_complete_table_and_mismatched_results(self):
        result = self.run_table()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        table = (self.root / "table.md").read_text()
        self.assertIn("| SR3 without class embedding | 20.00 +/- 0.00", table)
        self.assertIn("100.00% (2/2)", table)
        self.assertIn("Full-frame baseline comparable: False", table)

        path = self.root / "classifier_noclass" / "classifier_sr3_noclass_test_accuracy.json"
        data = json.loads(path.read_text())
        data["sr3_seed"] = 1
        path.write_text(json.dumps(data))
        result = self.run_table()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match", result.stderr)


if __name__ == "__main__":
    unittest.main()
