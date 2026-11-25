import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import create_step6_panel
import evaluate_landuse_classifier
import train_landuse_classifier
from landuse_classifier import normalize
from sr3 import SR3
from srcnn import SRCNN

ROOT = Path(__file__).resolve().parent


def small_classifier(num_classes, pretrained):
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, num_classes),
    )


class LandUseWorkflowTest(unittest.TestCase):
    def test_training_saved_predictions_and_classifier(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            split_data = {"images_dir": "images", "image_size": 256, "train": [], "val": [], "test": []}
            for class_index, name in enumerate(("alpha", "beta")):
                directory = root / "images" / name
                directory.mkdir(parents=True)
                for part in ("train", "val", "test"):
                    split_data[part].append(f"{name}/{part}.tif")
                    if part != "test":
                        Image.fromarray(np.full((256, 256, 3), 40 + class_index * 100, dtype=np.uint8)).save(
                            directory / f"{part}.tif"
                        )
            split = root / "split.json"
            split.write_text(json.dumps(split_data), encoding="utf-8")
            classifier = root / "classifier.pt"
            train_args = [
                "train_landuse_classifier.py", "--split", str(split), "--checkpoint", str(classifier),
                "--results-dir", str(root / "train_results"), "--epochs", "1",
                "--batch-size", "2", "--device", "cpu",
            ]
            with patch.object(sys, "argv", train_args), patch.object(
                train_landuse_classifier, "create_model", side_effect=small_classifier
            ) as factory:
                train_landuse_classifier.main()
            self.assertTrue(factory.call_args.kwargs["pretrained"])
            checkpoint = torch.load(classifier, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["classes"], ["alpha", "beta"])
            self.assertIn("validation_accuracy", checkpoint)

            for class_index, name in enumerate(("alpha", "beta")):
                Image.fromarray(np.full((256, 256, 3), 60 + class_index * 80, dtype=np.uint8)).save(
                    root / "images" / name / "test.tif"
                )
            sr3_model = SR3(steps=200, base=8, num_classes=2, use_class=True)
            sr3_checkpoint = root / "sr3.pt"
            torch.save({
                "model_state_dict": sr3_model.state_dict(), "steps": 200, "base": 8,
                "num_classes": 2, "use_class": True, "crop": 256,
            }, sr3_checkpoint)
            sr3_results = root / "sr3_results"
            command = [
                sys.executable, str(ROOT / "evaluate_sr3.py"), "--split", str(split),
                "--split-name", "test", "--checkpoint", str(sr3_checkpoint),
                "--results-dir", str(sr3_results), "--batch-size", "1", "--ddim-steps", "2",
                "--save-predictions", "--device", "cpu",
            ]
            result = subprocess.run(command, env=dict(os.environ, OMP_NUM_THREADS="1"),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metadata = json.loads((sr3_results / "sr3_test_metrics.json").read_text())
            self.assertEqual(metadata["prediction_format"], "npy_float32_hwc")
            with (sr3_results / "sr3_test_per_image.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(np.load(sr3_results / rows[0]["prediction_file"]).dtype, np.float32)

            output = root / "classifier_results"
            eval_args = [
                "evaluate_landuse_classifier.py", "--split", str(split), "--checkpoint", str(classifier),
                "--sr3-results-dir", str(sr3_results), "--results-dir", str(output), "--device", "cpu",
            ]
            frozen_model = small_classifier(2, pretrained=False)
            with patch.object(sys, "argv", eval_args), patch.object(
                evaluate_landuse_classifier, "create_model", return_value=frozen_model
            ) as factory:
                evaluate_landuse_classifier.main()
            self.assertFalse(factory.call_args.kwargs["pretrained"])
            self.assertFalse(frozen_model.training)
            self.assertTrue(all(not param.requires_grad for param in frozen_model.parameters()))
            summary = json.loads((output / "classifier_sr3_test_accuracy.json").read_text())
            self.assertEqual(summary["image_count"], 2)
            self.assertEqual(set(summary["methods"]), {"original", "bicubic", "sr3"})
            with (output / "classifier_sr3_test_per_image.csv").open(newline="", encoding="utf-8") as handle:
                details = list(csv.DictReader(handle))
            for method in ("original", "bicubic", "sr3"):
                self.assertEqual(summary["methods"][method]["correct"],
                                 sum(row[f"{method}_correct"] == "True" for row in details))

            srcnn_checkpoint = root / "srcnn.pt"
            srcnn = SRCNN()
            with torch.no_grad():
                for param in srcnn.parameters():
                    param.zero_()
                srcnn.layers[-1].bias.copy_(torch.tensor([-1.0, 0.5, 2.0]))
            torch.save({"model_state_dict": srcnn.state_dict()}, srcnn_checkpoint)
            srcnn_output = root / "classifier_with_srcnn"
            srcnn_args = [
                *eval_args, "--srcnn-checkpoint", str(srcnn_checkpoint),
                "--results-dir", str(srcnn_output),
            ]
            classifier_with_srcnn = small_classifier(2, pretrained=False)
            captured = []
            classifier_with_srcnn.register_forward_pre_hook(
                lambda module, inputs: captured.append(inputs[0].detach().cpu().clone())
            )
            with patch.object(sys, "argv", srcnn_args), patch.object(
                evaluate_landuse_classifier, "create_model", return_value=classifier_with_srcnn
            ):
                evaluate_landuse_classifier.main()
            with_srcnn = json.loads((srcnn_output / "classifier_sr3_test_accuracy.json").read_text())
            self.assertEqual(set(with_srcnn["methods"]), {"original", "bicubic", "srcnn", "sr3"})
            self.assertEqual(with_srcnn["srcnn_checkpoint"], str(srcnn_checkpoint.resolve()))
            self.assertEqual(len(captured), 2)
            for inputs in captured:
                self.assertEqual(inputs.shape[0], 4)
                expected_srcnn = torch.tensor([0.0, 0.5, 1.0]).view(1, 3, 1, 1).expand(1, 3, 256, 256)
                torch.testing.assert_close(inputs[2:3], normalize(expected_srcnn))
            with (srcnn_output / "classifier_sr3_test_per_image.csv").open(newline="", encoding="utf-8") as handle:
                srcnn_details = list(csv.DictReader(handle))
            self.assertEqual(with_srcnn["methods"]["srcnn"]["correct"],
                             sum(row["srcnn_correct"] == "True" for row in srcnn_details))

            panel = root / "panel.png"
            panel_args = [
                "create_step6_panel.py", "--split", str(split), "--sr3-results-dir", str(sr3_results),
                "--srcnn-checkpoint", str(srcnn_checkpoint), "--classes", "alpha", "beta",
                "--output", str(panel), "--device", "cpu",
            ]
            with patch.object(sys, "argv", panel_args):
                create_step6_panel.main()
            with Image.open(panel) as image:
                self.assertEqual(image.format, "PNG")
                self.assertGreater(image.width, image.height)

            split_text = split.read_text(encoding="utf-8")
            split.write_text(split_text + "\n", encoding="utf-8")
            with patch.object(sys, "argv", eval_args), self.assertRaisesRegex(ValueError, "different split"):
                evaluate_landuse_classifier.main()
            split.write_text(split_text, encoding="utf-8")

            csv_path = sr3_results / "sr3_test_per_image.csv"
            csv_bytes = csv_path.read_bytes()
            with csv_path.open("ab") as handle:
                handle.write(b"\n")
            with patch.object(sys, "argv", eval_args), patch.object(
                evaluate_landuse_classifier, "create_model", side_effect=small_classifier
            ), self.assertRaisesRegex(ValueError, "does not match its SR3 metrics summary"):
                evaluate_landuse_classifier.main()
            csv_path.write_bytes(csv_bytes)

            with (sr3_results / rows[0]["prediction_file"]).open("ab") as handle:
                handle.write(b"changed")
            with patch.object(sys, "argv", panel_args), self.assertRaisesRegex(ValueError, "prediction does not match"):
                create_step6_panel.main()
            with patch.object(sys, "argv", eval_args), patch.object(
                evaluate_landuse_classifier, "create_model", side_effect=small_classifier
            ), self.assertRaisesRegex(ValueError, "prediction does not match"):
                evaluate_landuse_classifier.main()


if __name__ == "__main__":
    unittest.main()
