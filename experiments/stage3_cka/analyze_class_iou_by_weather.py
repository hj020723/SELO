#!/usr/bin/env python3
"""Analyze class-wise IoU deltas by weather for a Stage3 CKA checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from selo.datasets.acdc import get_acdc_class_names
from selo.runtime import setup_logger

if __package__:
    from . import evaluate as evaluation
    from .run_paths import default_run_dir
    from .stage3_runtime import check_gpu_or_exit
else:
    import evaluate as evaluation
    from run_paths import default_run_dir
    from stage3_runtime import check_gpu_or_exit


STRUCTURE_CLASSES = {
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "vegetation",
    "terrain",
    "sky",
}
SMALL_OBJECT_CLASSES = {
    "pole",
    "traffic light",
    "traffic sign",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze class-wise IoU deltas by weather.")
    evaluation.add_evaluation_arguments(parser, evaluation.CONDITIONS)
    parser.add_argument("--output_dir", type=str, default=str(default_run_dir() / "analysis" / "class_iou_by_weather"))
    parser.add_argument("--focus_conditions", nargs="+", default=["rain", "snow"])
    parser.add_argument("--topk", type=int, default=5)
    return parser.parse_args()


def iou_from_hist(hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    true_positives = torch.diag(hist)
    ground_truth_counts = hist.sum(dim=1)
    prediction_counts = hist.sum(dim=0)
    union = ground_truth_counts + prediction_counts - true_positives
    iou = torch.full_like(true_positives, float("nan"), dtype=torch.float32)
    valid = union > 0
    iou[valid] = true_positives[valid] / union[valid] * 100.0
    return iou, ground_truth_counts, prediction_counts


def class_group(class_name: str) -> str:
    if class_name in STRUCTURE_CLASSES:
        return "large_structure"
    if class_name in SMALL_OBJECT_CLASSES:
        return "small_object"
    return "other"


def write_results_csv(out_path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "condition",
        "num_images",
        "class_id",
        "class_name",
        "class_group",
        "iou_base",
        "iou_adapt",
        "delta_abs",
        "gt_pixels",
        "pred_pixels_base",
        "pred_pixels_adapt",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_group_summary_csv(out_path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "condition",
        "num_images",
        "class_group",
        "num_valid_classes",
        "mean_delta_abs",
        "median_delta_abs",
        "max_delta_abs",
        "min_delta_abs",
        "top_positive_classes",
        "top_negative_classes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_metric_3dp(v: float) -> str:
    return "NaN" if (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def summarize_condition(rows: list[dict], condition: str, focus_topk: int) -> tuple[dict, str]:
    condition_rows = [r for r in rows if r["condition"] == condition]
    group_rows: list[dict] = []
    lines: list[str] = []
    valid_rows = [r for r in condition_rows if not math.isnan(float(r["delta_abs"]))]

    for group_name in ["large_structure", "small_object"]:
        class_rows = [r for r in valid_rows if r["class_group"] == group_name]
        deltas = [float(r["delta_abs"]) for r in class_rows]
        if deltas:
            largest_gains = sorted(class_rows, key=lambda x: float(x["delta_abs"]), reverse=True)[:focus_topk]
            largest_drops = sorted(class_rows, key=lambda x: float(x["delta_abs"]))[:focus_topk]
            entry = {
                "condition": condition,
                "num_images": condition_rows[0]["num_images"] if condition_rows else 0,
                "class_group": group_name,
                "num_valid_classes": len(deltas),
                "mean_delta_abs": float(sum(deltas) / len(deltas)),
                "median_delta_abs": float(torch.tensor(deltas).median().item()),
                "max_delta_abs": float(max(deltas)),
                "min_delta_abs": float(min(deltas)),
                "top_positive_classes": ", ".join(f"{r['class_name']}({_format_metric_3dp(float(r['delta_abs']))})" for r in largest_gains),
                "top_negative_classes": ", ".join(f"{r['class_name']}({_format_metric_3dp(float(r['delta_abs']))})" for r in largest_drops),
            }
        else:
            entry = {
                "condition": condition,
                "num_images": condition_rows[0]["num_images"] if condition_rows else 0,
                "class_group": group_name,
                "num_valid_classes": 0,
                "mean_delta_abs": float("nan"),
                "median_delta_abs": float("nan"),
                "max_delta_abs": float("nan"),
                "min_delta_abs": float("nan"),
                "top_positive_classes": "",
                "top_negative_classes": "",
            }
        group_rows.append(entry)

    large_structures = next(x for x in group_rows if x["class_group"] == "large_structure")
    small_objects = next(x for x in group_rows if x["class_group"] == "small_object")
    descending_rows = sorted(valid_rows, key=lambda x: float(x["delta_abs"]), reverse=True)
    ascending_rows = sorted(valid_rows, key=lambda x: float(x["delta_abs"]))
    top_gains = ", ".join(f"{r['class_name']}({_format_metric_3dp(float(r['delta_abs']))})" for r in descending_rows[:focus_topk]) or "none"
    top_drops = ", ".join(f"{r['class_name']}({_format_metric_3dp(float(r['delta_abs']))})" for r in ascending_rows[:focus_topk]) or "none"
    lines.append(f"### {condition}")
    lines.append("")
    lines.append("| group | mean_delta_abs | median_delta_abs | max_delta_abs | min_delta_abs |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| large_structure | {_format_metric_3dp(float(large_structures['mean_delta_abs']))} | {_format_metric_3dp(float(large_structures['median_delta_abs']))} | {_format_metric_3dp(float(large_structures['max_delta_abs']))} | {_format_metric_3dp(float(large_structures['min_delta_abs']))} |"
    )
    lines.append(
        f"| small_object | {_format_metric_3dp(float(small_objects['mean_delta_abs']))} | {_format_metric_3dp(float(small_objects['median_delta_abs']))} | {_format_metric_3dp(float(small_objects['max_delta_abs']))} | {_format_metric_3dp(float(small_objects['min_delta_abs']))} |"
    )
    lines.append("")
    lines.append(
        f"- large_structure positive: {large_structures['top_positive_classes'] or 'none'}"
    )
    lines.append(
        f"- large_structure negative: {large_structures['top_negative_classes'] or 'none'}"
    )
    lines.append(
        f"- small_object positive: {small_objects['top_positive_classes'] or 'none'}"
    )
    lines.append(
        f"- small_object negative: {small_objects['top_negative_classes'] or 'none'}"
    )
    lines.append(
        f"- overall top positive classes: {top_gains}"
    )
    lines.append(
        f"- overall top negative classes: {top_drops}"
    )
    if not math.isnan(float(large_structures["mean_delta_abs"])) and not math.isnan(float(small_objects["mean_delta_abs"])):
        if float(large_structures["mean_delta_abs"]) > float(small_objects["mean_delta_abs"]) + 0.01:
            judgement = "The pattern is more consistent with texture stabilization"
        elif float(small_objects["mean_delta_abs"]) > float(large_structures["mean_delta_abs"]) + 0.01:
            judgement = "The pattern is more consistent with semantic recovery"
        else:
            judgement = "The signals for texture stabilization and semantic recovery are similar in magnitude"
        lines.append(
            f"- Mean IoU change for large structures: {_format_metric_3dp(float(large_structures['mean_delta_abs']))}, "
            f"for small objects: {_format_metric_3dp(float(small_objects['mean_delta_abs']))}. {judgement}."
        )
    lines.append("")
    return {"large_structure": large_structures, "small_object": small_objects}, "\n".join(lines)


def write_summary_md(
    out_path: Path,
    *,
    args: argparse.Namespace,
    group_rows: list[dict],
    focus_sections: list[str],
) -> None:
    lines: list[str] = []
    lines.append("# Class-wise IoU By Weather")
    lines.append("")
    lines.append("## Preprocessing / Label Mapping / Resize-Crop Rule")
    lines.append("")
    lines.append(f"- Split: `{args.split}`")
    lines.append(f"- Resize the shorter side to `{args.resize}` pixels, then pad the height and width to multiples of 32 for evaluation.")
    lines.append("- Images are evaluated without cropping.")
    lines.append("- Label mapping: Cityscapes trainIds (`0..18`), ignore=`255`")
    lines.append("- Comparison: baseline(segformer base) vs adapted(Stage3 CKA adapter)")
    lines.append(
        "- Group split: `large_structure` = road/sidewalk/building/wall/fence/vegetation/terrain/sky, "
        "`small_object` = pole/traffic light/traffic sign/person/rider/car/truck/bus/train/motorcycle/bicycle"
    )
    lines.append("")
    lines.append("## Weather Overview")
    lines.append("")
    lines.append("| condition | class_group | num_valid_classes | mean_delta_abs | median_delta_abs | max_delta_abs | min_delta_abs |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in group_rows:
        lines.append(
            f"| {row['condition']} | {row['class_group']} | {row['num_valid_classes']} | "
            f"{_format_metric_3dp(float(row['mean_delta_abs']))} | {_format_metric_3dp(float(row['median_delta_abs']))} | "
            f"{_format_metric_3dp(float(row['max_delta_abs']))} | {_format_metric_3dp(float(row['min_delta_abs']))} |"
        )
    lines.append("")
    lines.append("## Rain / Snow Focus")
    lines.append("")
    lines.extend(focus_sections)
    lines.append("## Next Action")
    lines.append("")
    lines.append("- For rain and snow, inspect the qualitative panels for the classes with the largest IoU changes to see whether the errors involve boundaries or textures.")
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    check_gpu_or_exit("analysis")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("class_iou_by_weather", output_dir / "eval.log")
    logger.info("Args: " + " ".join(f"{k}={v}" for k, v in vars(args).items()))

    model = evaluation.load_model(args, logger)
    dataset = evaluation.build_dataset(args)
    if len(dataset) == 0:
        logger.error("No images with GT found for split=%s", args.split)
        return 1

    loader = evaluation.build_eval_loader(dataset, args)

    class_names = get_acdc_class_names()
    num_classes = int(args.num_classes)
    device = torch.device("cuda")
    conditions = list(args.conditions)
    baseline_histograms = {c: torch.zeros(num_classes, num_classes, device=device) for c in conditions}
    adapted_histograms = {c: torch.zeros(num_classes, num_classes, device=device) for c in conditions}
    condition_counts = dict.fromkeys(conditions, 0)

    for batch in tqdm(loader, desc="ClassIoUByWeather"):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        baseline_predictions, adapted_predictions = evaluation.predict_with_and_without_adapter(
            model, images, labels.shape[-2:]
        )

        for i in range(images.shape[0]):
            condition = str(batch["condition"][i])
            label = labels[i]
            mask = label != 255
            baseline_histogram = evaluation.fast_hist(baseline_predictions[i][mask], label[mask], num_classes)
            adapted_histogram = evaluation.fast_hist(adapted_predictions[i][mask], label[mask], num_classes)
            if condition in baseline_histograms:
                baseline_histograms[condition] += baseline_histogram
                adapted_histograms[condition] += adapted_histogram
                condition_counts[condition] += 1

    results_rows: list[dict] = []
    for condition in conditions:
        baseline_histogram = baseline_histograms[condition]
        adapted_histogram = adapted_histograms[condition]
        iou_base, gt_base, baseline_prediction = iou_from_hist(baseline_histogram)
        iou_adapt, _gt_adapt, adapted_prediction = iou_from_hist(adapted_histogram)
        for class_id, class_name in enumerate(class_names):
            baseline_iou = float(iou_base[class_id].item())
            adapted_iou = float(iou_adapt[class_id].item())
            delta = float(adapted_iou - baseline_iou) if not (math.isnan(baseline_iou) or math.isnan(adapted_iou)) else float("nan")
            results_rows.append(
                {
                    "condition": condition,
                    "num_images": int(condition_counts[condition]),
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "class_group": class_group(class_name),
                    "iou_base": baseline_iou,
                    "iou_adapt": adapted_iou,
                    "delta_abs": delta,
                    "gt_pixels": int(gt_base[class_id].item()),
                    "pred_pixels_base": int(baseline_prediction[class_id].item()),
                    "pred_pixels_adapt": int(adapted_prediction[class_id].item()),
                }
            )

    write_results_csv(output_dir / "results.csv", results_rows)

    group_rows: list[dict] = []
    focus_sections_map: dict[str, str] = {}
    for condition in conditions:
        group_map, section = summarize_condition(results_rows, condition, int(args.topk))
        focus_sections_map[condition] = section
        group_rows.append(group_map["large_structure"])
        group_rows.append(group_map["small_object"])

    write_group_summary_csv(output_dir / "group_summary.csv", group_rows)
    write_summary_md(
        output_dir / "summary.md",
        args=args,
        group_rows=group_rows,
        focus_sections=[focus_sections_map[focus_condition] for focus_condition in args.focus_conditions if focus_condition in focus_sections_map],
    )

    metrics = {
        "conditions": conditions,
        "focus_conditions": list(args.focus_conditions),
        "class_names": class_names,
        "num_images_by_condition": {c: int(condition_counts[c]) for c in conditions},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved: summary.md, results.csv, group_summary.csv, eval.log, metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
