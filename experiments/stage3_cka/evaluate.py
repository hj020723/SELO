#!/usr/bin/env python3
"""Evaluate stage3 CKA adapter and export summary/results/log artifacts."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from selo.datasets import ACDCEvalDataset
from selo.datasets.acdc import denormalize_image, get_acdc_class_colors, normalize_image
from selo.runtime import setup_logger

if __package__:
    from .adapter_model import Stage3CKAModel
    from .run_paths import default_run_dir
    from .stage3_runtime import check_gpu_or_exit
else:
    from adapter_model import Stage3CKAModel
    from run_paths import default_run_dir
    from stage3_runtime import check_gpu_or_exit


CONDITIONS = ["fog", "night", "rain", "snow"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate stage3 CKA adapter")
    add_evaluation_arguments(parser, CONDITIONS)
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = str(default_run_dir() / f"eval_{args.split}")
    return args


class ACDCTestWithGTDataset(Dataset):
    """Test split dataset using external GT root with trainId labels."""

    CONDITIONS = CONDITIONS

    def __init__(
        self,
        *,
        acdc_root: str,
        test_gt_dir: str,
        conditions: list[str],
        resize: int,
    ):
        super().__init__()
        self.conditions = conditions
        self.resize = int(resize)
        self.acdc_root = Path(acdc_root)
        self.test_gt_dir = Path(test_gt_dir)
        self.samples: list[tuple[Path, Path, str]] = []

        rgb_base = self._find_rgb_base(self.acdc_root)
        for condition in self.conditions:
            rgb_dir = rgb_base / condition / "test"
            if not rgb_dir.exists():
                continue
            for image_path in sorted(rgb_dir.rglob("*_rgb_anon.png")):
                relative_path = image_path.relative_to(rgb_dir)
                gt_name = image_path.name.replace("_rgb_anon.png", "_gt_labelTrainIds.png")
                gt_path = self.test_gt_dir / condition / "test" / relative_path.parent / gt_name
                if gt_path.exists():
                    self.samples.append((image_path, gt_path, condition))

    @staticmethod
    def _find_rgb_base(acdc_root: Path) -> Path:
        candidates = [
            acdc_root / "rgb_anon_trainvaltest" / "rgb_anon",
            acdc_root / "rgb_anon",
        ]
        for c in candidates:
            if c.exists():
                return c
        for p in acdc_root.rglob("rgb_anon"):
            if p.is_dir():
                return p
        raise FileNotFoundError(f"rgb_anon base not found under: {acdc_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        image_path, gt_path, condition = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        label = Image.open(gt_path)

        width, height = image.size
        if height < width:
            resized_height = self.resize
            resized_width = round(width * self.resize / height)
        else:
            resized_width = self.resize
            resized_height = round(height * self.resize / width)
        image = image.resize((resized_width, resized_height), Image.BILINEAR)
        label = label.resize((resized_width, resized_height), Image.NEAREST)

        pad_height = (32 - resized_height % 32) % 32
        pad_width = (32 - resized_width % 32) % 32
        if pad_height > 0 or pad_width > 0:
            image = TF.pad(image, [0, 0, pad_width, pad_height], padding_mode="reflect")
            label = TF.pad(label, [0, 0, pad_width, pad_height], fill=255)

        image_tensor = normalize_image(image)
        label_tensor = torch.from_numpy(np.array(label)).long()
        return {
            "image": image_tensor,
            "label": label_tensor,
            "condition": condition,
            "path": str(image_path),
        }


def add_evaluation_arguments(parser: argparse.ArgumentParser, conditions: list[str]) -> None:
    parser.add_argument("--acdc_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--test_gt_dir", type=str, default="")
    parser.add_argument("--conditions", nargs="+", default=conditions)
    parser.add_argument("--resize", type=int, default=1080)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--segformer_model", type=str, default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    parser.add_argument("--dino_model", type=str, default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--dino_layer", type=int, default=24)
    parser.add_argument("--num_classes", type=int, default=19)
    parser.add_argument("--adapter_bottleneck", type=int, default=0)
    parser.add_argument("--gate_bias_init", type=float, default=-4.0)
    parser.add_argument("--ckpt", type=str, required=True)


def load_model(args: argparse.Namespace, logger: logging.Logger) -> Stage3CKAModel:
    checkpoint = torch.load(args.ckpt, map_location="cpu")
    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    bottleneck = int(args.adapter_bottleneck) if int(args.adapter_bottleneck) > 0 else int(
        checkpoint_args.get("adapter_bottleneck", 128)
    )
    gate_bias_init = float(checkpoint_args.get("gate_bias_init", args.gate_bias_init))
    dino_layer = int(checkpoint_args.get("dino_layer", args.dino_layer))

    device = torch.device("cuda")
    model = Stage3CKAModel(
        segformer_model=args.segformer_model,
        dino_model=args.dino_model,
        dino_layer=dino_layer,
        num_classes=int(args.num_classes),
        adapter_bottleneck=bottleneck,
        gate_bias_init=gate_bias_init,
        enable_dino=False,
    ).to(device)
    adapter_state_dict = checkpoint["stage3_adapter"]
    missing_adapter, unexpected_adapter = model.stage3_adapter.load_state_dict(adapter_state_dict, strict=False)
    if missing_adapter or unexpected_adapter:
        logger.warning(
            "stage3_adapter load_state_dict(strict=False): missing=%s unexpected=%s",
            missing_adapter,
            unexpected_adapter,
        )
    model.stage3_gate.load_state_dict(checkpoint["stage3_gate"], strict=True)
    model.eval()
    logger.info("Loaded checkpoint: %s", args.ckpt)
    return model


def build_dataset(args: argparse.Namespace) -> Dataset:
    if args.split == "test" and args.test_gt_dir:
        return ACDCTestWithGTDataset(
            acdc_root=args.acdc_root,
            test_gt_dir=args.test_gt_dir,
            conditions=list(args.conditions),
            resize=int(args.resize),
        )
    return ACDCEvalDataset(
        root=args.acdc_root,
        split=args.split,
        conditions=list(args.conditions),
        resize=int(args.resize),
    )


def build_eval_loader(dataset: Dataset, args: argparse.Namespace) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.workers),
        pin_memory=True,
    )


@torch.no_grad()
def predict_with_and_without_adapter(
    model: Stage3CKAModel, images: torch.Tensor, output_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    def predict(enabled: bool) -> torch.Tensor:
        logits = model(images, adapter_enabled=enabled, use_dino=False, compute_logits=True,
                       need_stage4_anchor=False)["logits"]
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False).argmax(dim=1)

    return predict(False), predict(True)


def fast_hist(pred: torch.Tensor, label: torch.Tensor, n_class: int) -> torch.Tensor:
    mask = (label >= 0) & (label < n_class)
    return torch.bincount(
        n_class * label[mask].int() + pred[mask].int(),
        minlength=n_class * n_class,
    ).reshape(n_class, n_class).float()


def miou_from_hist(hist: torch.Tensor) -> float:
    iou = torch.diag(hist) / (hist.sum(dim=1) + hist.sum(dim=0) - torch.diag(hist) + 1e-6)
    valid = hist.sum(dim=1) > 0
    if not valid.any():
        return float("nan")
    return float(iou[valid].mean().item() * 100.0)


def _colorize_labels(mask: np.ndarray, colors: np.ndarray) -> np.ndarray:
    out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    valid = (mask >= 0) & (mask < len(colors))
    out[valid] = colors[mask[valid]]
    return out


def format_metric(v: float) -> str:
    return "NaN" if (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def _relative_change_percent(base: float, adapt: float) -> float:
    if math.isnan(base) or math.isnan(adapt):
        return float("nan")
    return float((adapt - base) / max(abs(base), 1e-6) * 100.0)


def write_results_csv(
    out_csv: Path,
    split: str,
    overall_n: int,
    overall_base: float,
    overall_adapt: float,
    cond_n: dict,
    cond_base: dict,
    cond_adapt: dict,
) -> None:
    del split
    lines = ["group_type,group_name,num_images,miou_base,miou_adapt,delta_abs,delta_rel_pct"]
    overall_delta = float(overall_adapt - overall_base) if not (math.isnan(overall_base) or math.isnan(overall_adapt)) else float("nan")
    lines.append(
        f"overall,all,{overall_n},{format_metric(overall_base)},{format_metric(overall_adapt)},{format_metric(overall_delta)},{format_metric(_relative_change_percent(overall_base, overall_adapt))}"
    )
    for condition in CONDITIONS:
        image_count = int(cond_n.get(condition, 0))
        baseline_miou = float(cond_base.get(condition, float("nan")))
        adapted_miou = float(cond_adapt.get(condition, float("nan")))
        miou_change = float(adapted_miou - baseline_miou) if not (math.isnan(baseline_miou) or math.isnan(adapted_miou)) else float("nan")
        relative_change = _relative_change_percent(baseline_miou, adapted_miou)
        lines.append(f"condition,{condition},{image_count},{format_metric(baseline_miou)},{format_metric(adapted_miou)},{format_metric(miou_change)},{format_metric(relative_change)}")
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_md(
    out_md: Path,
    *,
    args: argparse.Namespace,
    overall_n: int,
    overall_base: float,
    overall_adapt: float,
    cond_n: dict,
    cond_base: dict,
    cond_adapt: dict,
    failure_rows: list[dict],
    no_gt_test: bool,
) -> None:
    lines: list[str] = []
    lines.append("# Stage3 CKA Evaluation Summary")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Split: `{args.split}`")
    lines.append(f"- Conditions: `{', '.join(args.conditions)}`")
    lines.append(f"- Num images with GT: **{overall_n}**")
    lines.append("")
    lines.append("## Preprocessing / Label Mapping / Resize-Crop Rule")
    lines.append(f"- Resize short side: `{args.resize}`")
    lines.append("- Resize rule: keep aspect ratio")
    lines.append("- Pad rule: pad to multiple of 32 (`reflect` for image, `255` for ignore label)")
    lines.append("- Images are evaluated without cropping.")
    lines.append("- Label mapping: Cityscapes trainIds (`0..18`), ignore=`255`")
    if args.split == "test":
        if args.test_gt_dir:
            lines.append(f"- test GT source: `{args.test_gt_dir}`")
        else:
            lines.append("- Test labels are read from the default ACDC path. Missing labels are reported as `No GT`.")
    lines.append("")
    lines.append("## mIoU (%)")
    lines.append("| group | num_images | baseline | adapted | delta(abs) | delta(rel, %) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    overall_delta = float(overall_adapt - overall_base) if not (math.isnan(overall_base) or math.isnan(overall_adapt)) else float("nan")
    lines.append(
        f"| overall | {overall_n} | {format_metric(overall_base)} | {format_metric(overall_adapt)} | {format_metric(overall_delta)} | {format_metric(_relative_change_percent(overall_base, overall_adapt))} |"
    )
    for condition in CONDITIONS:
        baseline_miou = float(cond_base.get(condition, float('nan')))
        adapted_miou = float(cond_adapt.get(condition, float('nan')))
        miou_change = float(adapted_miou - baseline_miou) if not (math.isnan(baseline_miou) or math.isnan(adapted_miou)) else float("nan")
        relative_change = _relative_change_percent(baseline_miou, adapted_miou)
        lines.append(f"| {condition} | {int(cond_n.get(condition, 0))} | {format_metric(baseline_miou)} | {format_metric(adapted_miou)} | {format_metric(miou_change)} | {format_metric(relative_change)} |")
    lines.append("")

    if no_gt_test:
        lines.append("## Note")
        lines.append("- No ground-truth labels were found for the test split. The run completed with status `0 images / No GT`.")
        lines.append("")
        lines.append("## Failure examples (up to 3 panels)")
        lines.append("- No panels were generated because ground-truth labels were unavailable.")
        lines.append("")
        lines.append("## Next step")
        lines.append("- Set `--test_gt_dir` to the directory containing the test labels and rerun evaluation to compute metrics and generate panels.")
        lines.append("")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    lines.append("## Failure examples (up to 3 panels)")
    if not failure_rows:
        lines.append("- No failure examples were collected.")
    else:
        for i, row in enumerate(failure_rows, start=1):
            lines.append(
                f"- Case {i}: mIoU(adapt)={row['miou_adapt']:.2f}, mIoU(base)={row['miou_base']:.2f}, cond={row['condition']}, "
                f"file=`{row['file']}` | Possible cause: {row['reason']}"
            )
    lines.append("")
    lines.append("## Next step")
    lines.append("- Run one ablation with `--boundary_ratio_local` increased from 0.6 to 0.7.")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_no_gt_test_artifacts(args: argparse.Namespace, out_dir: Path, logger: logging.Logger) -> None:
    logger.info("No GT found for test split. This is treated as a normal situation.")
    cond_n = dict.fromkeys(CONDITIONS, 0)
    cond_base = {c: float("nan") for c in CONDITIONS}
    cond_adapt = {c: float("nan") for c in CONDITIONS}
    write_results_csv(out_dir / "results.csv", args.split, 0, float("nan"), float("nan"), cond_n, cond_base, cond_adapt)
    write_summary_md(
        out_md=out_dir / "summary.md",
        args=args,
        overall_n=0,
        overall_base=float("nan"),
        overall_adapt=float("nan"),
        cond_n=cond_n,
        cond_base=cond_base,
        cond_adapt=cond_adapt,
        failure_rows=[],
        no_gt_test=True,
    )
    metrics = {
        "overall_base": float("nan"),
        "overall_adapt": float("nan"),
        "overall_delta_abs": float("nan"),
        "overall_delta_rel_pct": float("nan"),
        "cond_base": {c: float("nan") for c in CONDITIONS},
        "cond_adapt": {c: float("nan") for c in CONDITIONS},
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    check_gpu_or_exit("evaluation")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    qualitative_dir = output_dir / "qualitative"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("stage3_cka_eval", output_dir / "eval.log")
    logger.info("Args: " + " ".join(f"{k}={v}" for k, v in vars(args).items()))

    device = torch.device("cuda")
    model = load_model(args, logger)
    dataset = build_dataset(args)
    if len(dataset) == 0:
        if args.split == "test":
            write_no_gt_test_artifacts(args, output_dir, logger)
            logger.info("Saved: summary.md, results.csv, eval.log, eval_metrics.json")
            return 0
        logger.error("No images with GT found for split=%s", args.split)
        return 1

    loader = build_eval_loader(dataset, args)

    num_classes = int(args.num_classes)
    total_baseline_histogram = torch.zeros(num_classes, num_classes, device=device)
    total_adapted_histogram = torch.zeros(num_classes, num_classes, device=device)
    baseline_histograms = {c: torch.zeros(num_classes, num_classes, device=device) for c in CONDITIONS}
    adapted_histograms = {c: torch.zeros(num_classes, num_classes, device=device) for c in CONDITIONS}
    condition_counts = dict.fromkeys(CONDITIONS, 0)

    failure_pool: list[dict] = []
    colors = get_acdc_class_colors()
    reason_by_cond = {
        "fog": "Low contrast blurs the boundaries of distant objects, making classes harder to distinguish.",
        "night": "In low light, the road–sidewalk boundary and the outlines of moving objects are harder to distinguish.",
        "rain": "Reflections on wet pavement make vehicles harder to distinguish from the road.",
        "snow": "Snow makes surface textures more uniform, obscuring the road–sidewalk boundary and small objects.",
    }

    for batch in tqdm(loader, desc="Evaluation"):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        baseline_predictions, adapted_predictions = predict_with_and_without_adapter(
            model, images, labels.shape[-2:]
        )

        for i in range(images.shape[0]):
            condition = str(batch["condition"][i])
            path = str(batch["path"][i])
            baseline_prediction = baseline_predictions[i]
            adapted_prediction = adapted_predictions[i]
            label = labels[i]
            mask = label != 255
            baseline_histogram = fast_hist(baseline_prediction[mask], label[mask], num_classes)
            adapted_histogram = fast_hist(adapted_prediction[mask], label[mask], num_classes)
            total_baseline_histogram += baseline_histogram
            total_adapted_histogram += adapted_histogram
            if condition in baseline_histograms:
                baseline_histograms[condition] += baseline_histogram
                adapted_histograms[condition] += adapted_histogram
                condition_counts[condition] += 1

            baseline_image_miou = miou_from_hist(baseline_histogram)
            adapted_image_miou = miou_from_hist(adapted_histogram)
            record = {
                "miou_base": baseline_image_miou if not math.isnan(baseline_image_miou) else 999.0,
                "miou_adapt": adapted_image_miou if not math.isnan(adapted_image_miou) else 999.0,
                "image": images[i].detach().cpu(),
                "pred": adapted_prediction.detach().cpu(),
                "gt": label.detach().cpu(),
                "condition": condition,
                "path": path,
            }
            if len(failure_pool) < 3:
                failure_pool.append(record)
            else:
                # Keep only global worst-3 (lower mIoU is worse).
                highest_miou_index = int(np.argmax([float(x["miou_adapt"]) for x in failure_pool]))
                if float(record["miou_adapt"]) < float(failure_pool[highest_miou_index]["miou_adapt"]):
                    failure_pool[highest_miou_index] = record

    overall_n = int(sum(condition_counts.values()))
    overall_base = miou_from_hist(total_baseline_histogram)
    overall_adapt = miou_from_hist(total_adapted_histogram)
    baseline_by_condition = {c: miou_from_hist(baseline_histograms[c]) if condition_counts[c] > 0 else float("nan") for c in CONDITIONS}
    adapted_by_condition = {c: miou_from_hist(adapted_histograms[c]) if condition_counts[c] > 0 else float("nan") for c in CONDITIONS}

    # Pick worst 3 samples globally.
    failure_rows: list[dict] = []
    failure_pool = sorted(failure_pool, key=lambda x: float(x["miou_adapt"]))[:3]
    for rank, item in enumerate(failure_pool, start=1):
        image = denormalize_image(item["image"])
        prediction = item["pred"].numpy().astype(np.int64)
        ground_truth = item["gt"].numpy().astype(np.int64)
        prediction_colors = _colorize_labels(prediction, colors)
        ground_truth_colors = _colorize_labels(ground_truth, colors)
        panel = np.concatenate([image, prediction_colors, ground_truth_colors], axis=1)
        output_name = f"failure_{rank:02d}_{Path(item['path']).name}"
        output_path = qualitative_dir / output_name
        Image.fromarray(panel).save(output_path)
        condition = str(item["condition"])
        failure_rows.append(
            {
                "miou_base": float(item["miou_base"]),
                "miou_adapt": float(item["miou_adapt"]),
                "condition": condition,
                "file": str(output_path.relative_to(output_dir)),
                "reason": reason_by_cond.get(condition, "Ambiguous boundaries and textures can lead to more classification errors."),
            }
        )

    write_results_csv(
        output_dir / "results.csv",
        args.split,
        overall_n,
        overall_base,
        overall_adapt,
        condition_counts,
        baseline_by_condition,
        adapted_by_condition,
    )
    write_summary_md(
        out_md=output_dir / "summary.md",
        args=args,
        overall_n=overall_n,
        overall_base=overall_base,
        overall_adapt=overall_adapt,
        cond_n=condition_counts,
        cond_base=baseline_by_condition,
        cond_adapt=adapted_by_condition,
        failure_rows=failure_rows,
        no_gt_test=False,
    )
    metrics = {
        "overall_base": float(overall_base),
        "overall_adapt": float(overall_adapt),
        "overall_delta_abs": float(overall_adapt - overall_base) if not (math.isnan(overall_base) or math.isnan(overall_adapt)) else float("nan"),
        "overall_delta_rel_pct": float(_relative_change_percent(overall_base, overall_adapt)),
        "cond_base": {k: float(v) for k, v in baseline_by_condition.items()},
        "cond_adapt": {k: float(v) for k, v in adapted_by_condition.items()},
    }
    (output_dir / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Overall mIoU(base/adapt): %s / %s", format_metric(overall_base), format_metric(overall_adapt))
    logger.info(
        "Condition mIoU(base/adapt): "
        + ", ".join(f"{c}={format_metric(float(baseline_by_condition[c]))}/{format_metric(float(adapted_by_condition[c]))}" for c in CONDITIONS)
    )
    logger.info("Saved: summary.md, results.csv, eval.log, eval_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
