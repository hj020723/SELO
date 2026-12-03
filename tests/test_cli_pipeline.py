"""Exercise the installed command modules on CPU with local models and images."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    DINOv3ViTConfig,
    DINOv3ViTModel,
    SegformerConfig,
    SegformerForSemanticSegmentation,
)


def create_test_models(root):
    segformer = SegformerForSemanticSegmentation(SegformerConfig(
        hidden_sizes=[32, 64, 160, 256], depths=[1, 1, 1, 1],
        num_attention_heads=[1, 2, 5, 8], decoder_hidden_size=16, num_labels=19,
    ))
    # Predict class zero everywhere so the validation fixture has a known IoU.
    with torch.no_grad():
        classifier = segformer.decode_head.classifier
        classifier.weight.zero_()
        classifier.bias.zero_()
        classifier.bias[0] = 1
    segformer.save_pretrained(root / "segformer-b0")
    teacher = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=128, patch_size=16, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, num_register_tokens=2,
    ))
    teacher.save_pretrained(root / "teacher")


def create_acdc_fixture(root):
    pixels = np.random.default_rng(7).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    for condition, split in (("fog", "train"), ("fog", "val"), ("rain", "val")):
        image_dir = root / "rgb_anon" / condition / split / "sequence"
        image_dir.mkdir(parents=True)
        Image.fromarray(pixels).save(image_dir / "sample_rgb_anon.png")
    for condition, class_id in (("fog", 0), ("rain", 1)):
        label_dir = root / "gt" / condition / "val" / "sequence"
        label_dir.mkdir(parents=True)
        Image.new("L", (128, 128), color=class_id).save(label_dir / "sample_gt_labelTrainIds.png")


class CommandSmokeTest(unittest.TestCase):
    def run_cli(self, root, command, *args):
        common_args = [
            "--device", "cpu", "--acdc_root", "acdc", "--conditions", "fog",
            "--segformer_model", "./segformer-b0", "--dino_model", "./teacher",
            "--batch_size", "1", "--workers", "0", "--resize", "128",
            "--adapter_hidden_ratio", "0.25",
        ]
        test_env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1", "HF_HOME": str(root / "hf"),
            "MPLCONFIGDIR": str(root / "mpl"), "OMP_NUM_THREADS": "1",
        }
        result = subprocess.run(
            [sys.executable, "-m", f"selo.cli.{command}", *common_args, *args],
            cwd=root, env=test_env, capture_output=True, text=True, timeout=180, check=False,
        )
        self.assertEqual(result.returncode, 0, f"{command}\n{result.stdout}\n{result.stderr}")

    def test_train_evaluate_diagnose(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                create_test_models(root)
            create_acdc_fixture(root / "acdc")

            affinity_args = ["--affinity_k", "3", "--affinity_anchors", "3", "--affinity_candidates", "5"]
            self.run_cli(
                root, "train", *affinity_args, "--epochs", "1", "--crop_size", "128",
                "--proj_mlp_hidden", "13", "--output_dir", "training", "--diag_anchor_every", "1",
            )
            self.assertEqual(len(list((root / "training/diag_train_anchors/fog").glob("*.png"))), 1)
            checkpoint = "training/adapter.pth"
            checkpoint_state = torch.load(root / checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint_state["args"]["proj_mlp_hidden"], 13)
            trained_weight = checkpoint_state["stage3_adapter"]["conv2.weight"]
            self.assertTrue(torch.isfinite(trained_weight).all().item())
            # This convolution starts at zero, so a nonzero value verifies an update.
            self.assertGreater(torch.count_nonzero(trained_weight).item(), 0)
            self.assertTrue(checkpoint_state["stage3_proj"])

            self.run_cli(
                root, "evaluate", "--ckpt", checkpoint, "--output_dir", "evaluation",
                "--qual_dir", "evaluation/qual", "--results_path", "evaluation/results.csv",
                "--exp_id", "smoke", "--split", "val", "--conditions", "fog", "rain", "--batch_size", "2",
            )
            with (root / "evaluation/results.csv").open(newline="") as results_file:
                rows = list(csv.DictReader(results_file))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["exp_id"], rows[0]["split"]), ("smoke", "val"))
            # Both images share a batch. Only the fog image belongs to class zero.
            self.assertEqual(float(rows[0]["overall"]), 25.0)
            self.assertEqual(float(rows[0]["rain"]), 0.0)
            self.assertEqual(len(list((root / "evaluation/qual/rain").glob("*.png"))), 1)
            self.assertEqual(float(rows[0]["fog"]), 100.0)

            self.run_cli(
                root, "diagnose", *affinity_args, "--ckpt", checkpoint, "--split", "val",
                "--data_mode", "full_frame", "--mode", "full", "--steps", "1",
                "--output_dir", "diagnostics",
            )
            diagnostics = root / "diagnostics"
            for group, expected_count in (("candidates", 5), ("selected", 3)):
                entropy = np.loadtxt(diagnostics / f"teacher_entropy_{group}.csv", delimiter=",")
                self.assertEqual(entropy.size, expected_count)
                self.assertTrue(np.all(np.isfinite(entropy)))
                self.assertTrue(np.all((entropy >= 0) & (entropy <= np.log(9) + 1e-5)))
            overlay_paths = list((diagnostics / "delta" / "fog").glob("*.png"))
            self.assertEqual(len(overlay_paths), 1)
            with Image.open(overlay_paths[0]) as overlay:
                self.assertEqual((overlay.format, overlay.size), ("PNG", (128, 128)))
                self.assertGreater(np.asarray(overlay).std(), 0)


if __name__ == "__main__":
    unittest.main()
