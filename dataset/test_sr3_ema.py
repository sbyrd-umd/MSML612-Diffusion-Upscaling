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

ROOT = Path(__file__).resolve().parent


class SR3EMATest(unittest.TestCase):
    def test_training_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "images" / "class1"
            image_dir.mkdir(parents=True)
            image = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
            Image.fromarray(image).save(image_dir / "image.tif")
            paths = ["class1/image.tif"]
            split = root / "split.json"
            split.write_text(json.dumps({
                "images_dir": "images", "image_size": 256,
                "train": paths, "val": paths, "test": [],
            }), encoding="utf-8")
            checkpoint = root / "checkpoints" / "best.pt"
            last = checkpoint.with_name("sr3_last.pt")
            env = dict(os.environ, OMP_NUM_THREADS="1")
            train = [
                sys.executable, str(ROOT / "train_sr3.py"),
                "--split", str(split), "--checkpoint", str(checkpoint),
                "--results-dir", str(root / "history"), "--batch-size", "1",
                "--crop", "8", "--base", "8", "--device", "cpu",
            ]

            def run(command, success=True):
                result = subprocess.run(command, env=env, text=True, capture_output=True)
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result

            run(train + ["--epochs", "1"])
            original = torch.load(last, map_location="cpu", weights_only=True)
            self.assertNotIn("ema_state_dict", original)
            run(train + ["--epochs", "2", "--resume", str(last), "--ema-decay", "0.5"])
            first = torch.load(last, map_location="cpu", weights_only=True)
            self.assertEqual(first["ema_decay"], 0.5)
            for name, value in first["ema_state_dict"].items():
                torch.testing.assert_close(
                    value, (original["model_state_dict"][name] + first["model_state_dict"][name]) / 2
                )

            result = run(train + ["--epochs", "3", "--resume", str(last)], success=False)
            self.assertIn("pass --ema-decay", result.stderr)
            result = run(train + ["--epochs", "3", "--resume", str(last), "--ema-decay", "0.9"], success=False)
            self.assertIn("EMA decay does not match", result.stderr)
            run(train + ["--epochs", "3", "--resume", str(last), "--ema-decay", "0.5"])
            second = torch.load(last, map_location="cpu", weights_only=True)
            for name, value in second["ema_state_dict"].items():
                torch.testing.assert_close(
                    value, (first["ema_state_dict"][name] + second["model_state_dict"][name]) / 2
                )

            evaluate = [
                sys.executable, str(ROOT / "evaluate_sr3_imp.py"),
                "--split", str(split), "--checkpoint", str(last), "--batch-size", "1",
                "--ddim-steps", "2", "--device", "cpu",
            ]
            for weight_type, flag in (("model", []), ("ema", ["--use-ema"])):
                output = root / weight_type
                run(evaluate + ["--results-dir", str(output)] + flag)
                summary = json.loads((output / "sampling_comparison_val.json").read_text(encoding="utf-8"))
                self.assertEqual(summary[0]["weights"], weight_type)
                self.assertEqual(summary[0]["ema_decay"], 0.5 if flag else None)

            ema_as_model = root / "ema_as_model.pt"
            torch.save({**second, "model_state_dict": second["ema_state_dict"]}, ema_as_model)
            direct = root / "direct"
            run([
                sys.executable, str(ROOT / "evaluate_sr3.py"),
                "--split", str(split), "--checkpoint", str(ema_as_model),
                "--results-dir", str(direct), "--batch-size", "1",
                "--ddim-steps", "2", "--device", "cpu",
            ])
            self.assertEqual(
                (root / "ema" / "ddim_2" / "sr3_val_per_image.csv").read_bytes(),
                (direct / "sr3_val_per_image.csv").read_bytes(),
            )
            self.assertNotEqual(
                (root / "model" / "ddim_2" / "sr3_val_per_image.csv").read_bytes(),
                (direct / "sr3_val_per_image.csv").read_bytes(),
            )

            raw_checkpoint = root / "raw.pt"
            torch.save(original, raw_checkpoint)
            missing = run([
                sys.executable, str(ROOT / "evaluate_sr3.py"),
                "--checkpoint", str(raw_checkpoint), "--use-ema", "--device", "cpu",
            ], success=False)
            self.assertIn("does not contain EMA weights", missing.stderr)


if __name__ == "__main__":
    unittest.main()
