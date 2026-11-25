import csv
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("compare_test_results.py")


class CompareTestResultsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.split = self.root / "split.json"
        self.split.write_text(json.dumps({"test": ["class/a.tif", "class/b.tif"]}))
        rows = {
            "bicubic": [(10, 0.8, 0.6), (20, 0.7, 0.4)],
            "srcnn": [(12, 0.9, 0.3), (21, 0.6, 0.2)],
            "sr3": [(11, 0.8, 0.4), (19, 0.8, 0.2)],
        }
        for method, values in rows.items():
            path = self.root / f"{method}_test_per_image.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("image", "psnr", "ssim", "lpips"))
                for image, row in zip(("class/a.tif", "class/b.tif"), values):
                    writer.writerow((image, *row))
            summary = {
                "split": "test", "image_count": 2, "lpips_network": "alex",
                "metrics": {
                    metric: {"mean": statistics.fmean(v[i] for v in values),
                             "std": statistics.pstdev(v[i] for v in values)}
                    for i, metric in enumerate(("psnr", "ssim", "lpips"))
                },
            }
            if method == "sr3":
                summary.update({
                    "checkpoint": "sr3.pt", "weights": "ema", "sampling_steps": 50,
                    "seed": 612, "train_crop": 64, "score_size": 256,
                    "comparable_to_full_frame_baselines": False,
                })
            (self.root / f"{method}_test_metrics.json").write_text(json.dumps(summary))

    def run_comparison(self):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--results-dir", str(self.root), "--split", str(self.split)],
            capture_output=True, text=True,
        )

    def test_paired_wins_ties_and_warning(self):
        result = self.run_comparison()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("not comparable", result.stdout)
        summary = json.loads((self.root / "comparison_test_summary.json").read_text())
        self.assertEqual(summary["image_count"], 2)
        self.assertEqual(summary["methods"]["sr3"]["psnr"], {"mean": 15, "std": 4})
        comparison = summary["comparisons"]["sr3_over_bicubic"]
        self.assertEqual(comparison["psnr"]["wins"], 1)
        self.assertEqual(comparison["ssim"]["ties"], 1)
        self.assertEqual(comparison["lpips"]["wins"], 2)
        self.assertEqual(summary["comparisons"]["sr3_over_srcnn"]["lpips"]["ties"], 1)

    def test_rejects_duplicate_or_missing_images(self):
        path = self.root / "sr3_test_per_image.csv"
        with path.open("a", encoding="utf-8") as handle:
            handle.write("class/a.tif,11,0.8,0.4\n")
        result = self.run_comparison()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate image", result.stderr)

        with path.open("w", encoding="utf-8") as handle:
            handle.write("image,psnr,ssim,lpips\nclass/a.tif,11,0.8,0.4\n")
        result = self.run_comparison()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match the complete test split", result.stderr)

    def test_rejects_stale_summaries_and_lpips_mismatch(self):
        path = self.root / "srcnn_test_metrics.json"
        metadata = json.loads(path.read_text())
        metadata["metrics"]["psnr"]["mean"] = 0
        path.write_text(json.dumps(metadata))
        result = self.run_comparison()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("summary does not match", result.stderr)

        metadata["metrics"]["psnr"]["mean"] = 16.5
        metadata["lpips_network"] = "vgg"
        path.write_text(json.dumps(metadata))
        result = self.run_comparison()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LPIPS network differs", result.stderr)


if __name__ == "__main__":
    unittest.main()
