#!/usr/bin/env python3
"""Evaluate segmentation metrics and save the lowest-scoring examples."""

import argparse
import subprocess
from collections import defaultdict
from importlib import resources
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from selo.cli._common import (
    add_model_arguments,
    add_projector_arguments,
    load_eval_model,
)
from selo.datasets import ACDCEvalDataset, get_acdc_class_names
from selo.datasets.acdc import IMAGENET_MEAN, IMAGENET_STD, get_acdc_class_colors
from selo.runtime import resolve_device, setup_logger


def fast_hist(pred: torch.Tensor, label: torch.Tensor, n: int) -> torch.Tensor:
    mask = (label >= 0) & (label < n)
    return torch.bincount(
        n * label[mask].int() + pred[mask].int(),
        minlength=n ** 2
    ).reshape(n, n).float()


def _class_iou(hist: torch.Tensor) -> torch.Tensor:
    intersection = hist.diag()
    return intersection / (hist.sum(dim=1) + hist.sum(dim=0) - intersection + 1e-6)


def miou_from_hist(hist: torch.Tensor) -> float:
    valid = hist.sum(dim=1) > 0
    return _class_iou(hist)[valid].mean().item() * 100 if valid.any() else 0.0


def parse_baseline():
    baseline_path = resources.files("selo.resources").joinpath("acdc_baseline_metrics.md")
    lines = baseline_path.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        if line.startswith("| val "):
            columns = [cell.strip() for cell in line.strip().strip("|").split("|")]
            overall = float(columns[1])
            fog = float(columns[2])
            rain = float(columns[3])
            snow = float(columns[4])
            night = float(columns[5])
            mean_condition_miou = float(np.mean([fog, rain, snow, night]))
            return {
                "overall": overall,
                "fog": fog,
                "rain": rain,
                "snow": snow,
                "night": night,
                "avg": mean_condition_miou,
            }
    raise RuntimeError(f"baseline val row not found: {baseline_path}")


def colorize_mask(mask: np.ndarray, colors: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    rgb_mask = np.zeros((height, width, 3), dtype=np.uint8)
    valid = (mask >= 0) & (mask < len(colors))
    rgb_mask[valid] = colors[mask[valid]]
    return rgb_mask


def save_failure_cases(failure_dict, out_dir: Path):
    colors = get_acdc_class_colors()
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)

    for condition, failures in failure_dict.items():
        condition_dir = out_dir / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        for rank, item in enumerate(sorted(failures, key=lambda x: x["miou"])):
            image = item["image"].cpu().numpy().transpose(1, 2, 0)
            image = (image * std + mean) * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)

            prediction = item["pred"].cpu().numpy().astype(np.int64)
            ground_truth = item["gt"].cpu().numpy().astype(np.int64)

            prediction_rgb = colorize_mask(prediction, colors)
            ground_truth_rgb = colorize_mask(ground_truth, colors)

            comparison = np.concatenate([image, prediction_rgb, ground_truth_rgb], axis=1)
            name = Path(item["path"]).name
            output_path = condition_dir / f"rank{rank+1}_miou{item['miou']:.2f}_{name}"
            Image.fromarray(comparison).save(output_path)


def get_commit():
    project_dir = Path(__file__).resolve().parents[3]
    if not (project_dir / ".git").exists():
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_dir, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args():
    parser = argparse.ArgumentParser(description="SELO v0 evaluation")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--acdc_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--conditions", nargs="+", default=["fog", "night", "rain", "snow"])
    parser.add_argument("--resize", type=int, default=1080)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)

    add_model_arguments(parser)
    add_projector_arguments(parser)

    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--qual_dir", type=str, required=True)
    parser.add_argument("--exp_id", type=str, default="E1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--results_path", type=str, default="logs/results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("selo_v0_eval", output_dir / "eval.log")
    logger.info("Starting evaluation...")
    logger.info("Args: " + " ".join(f"{key}={value}" for key, value in vars(args).items()))

    dataset = ACDCEvalDataset(
        root=args.acdc_root,
        split=args.split,
        conditions=args.conditions,
        resize=args.resize,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model, projector_type, projector_hidden_dim = load_eval_model(args, device)
    logger.info(f"Loaded adapter checkpoint: {args.ckpt}")
    logger.info(f"Projector: type={projector_type} mlp_hidden={projector_hidden_dim}")
    adapter_scale = model.stage3_adapter.scale.detach().float()
    logger.info(f"Adapter scale: mean={adapter_scale.mean().item():.6f} |max|={adapter_scale.abs().max().item():.6f}")

    num_classes = args.num_classes
    confusion_matrix = torch.zeros(num_classes, num_classes, device=device)
    confusion_by_condition = defaultdict(lambda: torch.zeros(num_classes, num_classes, device=device))

    failures_by_condition = defaultdict(list)
    max_failures_per_condition = 3

    logged_feature_delta = False
    for batch in tqdm(loader, desc="Evaluation"):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        with torch.no_grad():
            outputs = model(images, use_dino=False)
            logits = outputs["logits"]
            if not logged_feature_delta:
                raw_features = outputs["stage3_raw"]
                adapted_features = outputs["stage3_adapt"]
                feature_delta = (adapted_features - raw_features).pow(2).mean().sqrt().item()
                logger.info(f"Stage3 adapt delta (L2 mean sqrt): {feature_delta:.6f}")
                logged_feature_delta = True

        logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        predictions = logits.argmax(dim=1)

        for prediction, label, image, path, condition in zip(
            predictions, labels, images, batch["path"], batch["condition"], strict=True
        ):
            image_confusion = fast_hist(prediction, label, num_classes)
            confusion_matrix += image_confusion
            confusion_by_condition[condition] += image_confusion

            miou = miou_from_hist(image_confusion)
            failures = failures_by_condition[condition]
            record = {
                "miou": miou,
                "image": image.detach().cpu(),
                "pred": prediction.detach().cpu(),
                "gt": label.detach().cpu(),
                "path": path,
            }
            if len(failures) < max_failures_per_condition:
                failures.append(record)
            else:
                highest_miou_index = int(np.argmax([case["miou"] for case in failures]))
                if miou < failures[highest_miou_index]["miou"]:
                    failures[highest_miou_index] = record

    overall_miou = miou_from_hist(confusion_matrix)
    class_iou = _class_iou(confusion_matrix).cpu().numpy()
    miou_by_condition = {
        weather: miou_from_hist(condition_confusion)
        for weather, condition_confusion in confusion_by_condition.items()
    }
    mean_condition_miou = float(
        np.mean([miou_by_condition.get(weather, 0.0) for weather in ["fog", "rain", "snow", "night"]])
    )

    logger.info(f"Overall mIoU: {overall_miou:.2f}%")
    if miou_by_condition:
        condition_scores = [
            f"{weather}={miou_by_condition[weather]:.2f}%" for weather in sorted(miou_by_condition.keys())
        ]
        logger.info("Condition mIoU: " + ", ".join(condition_scores))

    class_names = get_acdc_class_names()
    for class_index, name in enumerate(class_names):
        logger.info(f"class_iou/{name}: {float(class_iou[class_index]) * 100:.2f}%")

    save_failure_cases(failures_by_condition, Path(args.qual_dir))

    baseline = parse_baseline()
    baseline_delta = mean_condition_miou - baseline["avg"]

    results_path = Path(args.results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    header = "exp_id,commit,seed,epochs,split,overall,fog,rain,snow,night,avg,delta_baseline,run_dir"
    row = ",".join([
        args.exp_id,
        get_commit(),
        str(args.seed),
        str(args.epochs),
        args.split,
        f"{overall_miou:.2f}",
        f"{miou_by_condition.get('fog', 0.0):.2f}",
        f"{miou_by_condition.get('rain', 0.0):.2f}",
        f"{miou_by_condition.get('snow', 0.0):.2f}",
        f"{miou_by_condition.get('night', 0.0):.2f}",
        f"{mean_condition_miou:.2f}",
        f"{baseline_delta:.2f}",
        str(output_dir),
    ])
    if not results_path.exists():
        results_path.write_text(header + "\n" + row + "\n")
    else:
        with results_path.open("a") as results_file:
            results_file.write(row + "\n")


if __name__ == "__main__":
    main()
