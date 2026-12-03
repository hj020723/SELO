#!/usr/bin/env python3
"""Find best DINO layer <-> SegFormer stage mapping on ACDC with CKA/SSM."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from selo.datasets.acdc import denormalize_image
from selo.models.dino_teacher import DinoTeacher
from selo.models.segformer_backbone import SegFormerBackbone
from selo.runtime import setup_logger

if __package__:
    from . import layer_utils as layers
else:
    import layer_utils as layers


class ACDCAllImagesDataset(Dataset):
    def __init__(
        self,
        items: list[layers.ImageItem],
        resize_short: int = 384,
        pad_multiple: int = 32,
        square_crop_size: int = 0,
    ):
        self.items = items
        self.resize_short = int(resize_short)
        self.pad_multiple = int(pad_multiple)
        self.square_crop_size = int(square_crop_size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        image = layers.load_resized_image(
            item.path, self.resize_short, self.square_crop_size, self.pad_multiple
        )
        return {
            "image": layers.normalize_image(image),
            "path": str(item.path),
            "condition": item.condition,
            "split_dir": item.split_dir,
            "is_ref": int(item.is_ref),
        }


def pool_tokens(feat: torch.Tensor, grid_size: int) -> torch.Tensor:
    pooled = layers.resize_feature_to_grid(feat, grid_size)
    # [B, C, H, W] -> [B, N, C]
    return pooled.flatten(2).transpose(1, 2).contiguous()


def linear_cka(tokens_x: torch.Tensor, tokens_y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # tokens: [N, C]
    x = tokens_x - tokens_x.mean(dim=0, keepdim=True)
    y = tokens_y - tokens_y.mean(dim=0, keepdim=True)

    x_ty = x.transpose(0, 1) @ y
    hsic = torch.sum(x_ty * x_ty)

    x_tx = x.transpose(0, 1) @ x
    y_ty = y.transpose(0, 1) @ y
    denom = torch.sqrt(torch.sum(x_tx * x_tx) * torch.sum(y_ty * y_ty) + eps)
    return (hsic / denom).clamp(min=-1.0, max=1.0)


def ssm_signature(tokens: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # tokens: [N, C]
    normalized_tokens = F.normalize(tokens, dim=1)
    ssm = normalized_tokens @ normalized_tokens.transpose(0, 1)  # [N, N]
    token_count = ssm.shape[0]
    upper_indices = torch.triu_indices(token_count, token_count, offset=1, device=ssm.device)
    signature = ssm[upper_indices[0], upper_indices[1]]
    signature = signature - signature.mean()
    return signature / (signature.norm() + eps)


def ssm_similarity(sig_a: torch.Tensor, sig_b: torch.Tensor) -> torch.Tensor:
    return (sig_a * sig_b).sum().clamp(min=-1.0, max=1.0)


def write_results_csv(
    out_csv: Path,
    layer_ids: list[int],
    cka_overall: np.ndarray,
    ssm_overall: np.ndarray,
    cka_by_cond: dict[str, np.ndarray],
    ssm_by_cond: dict[str, np.ndarray],
    n_overall: int,
    n_by_cond: dict[str, int],
    cka_by_split: dict[str, np.ndarray],
    ssm_by_split: dict[str, np.ndarray],
    n_by_split: dict[str, int],
    cka_by_ref: dict[str, np.ndarray],
    ssm_by_ref: dict[str, np.ndarray],
    n_by_ref: dict[str, int],
) -> None:
    with out_csv.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "group_type",
                "group_name",
                "num_images",
                "dino_layer",
                "segformer_stage",
                "cka_mean",
                "ssm_mean",
            ]
        )

        def write_group_rows(group_type: str, group_name: str, n_img: int, cka: np.ndarray, ssm: np.ndarray):
            for layer_idx, layer in enumerate(layer_ids):
                for stage_idx, stage_name in enumerate(layers.STAGE_NAMES):
                    writer.writerow(
                        [
                            group_type,
                            group_name,
                            n_img,
                            int(layer),
                            stage_name,
                            float(cka[layer_idx, stage_idx]),
                            float(ssm[layer_idx, stage_idx]),
                        ]
                    )

        write_group_rows("overall", "all", n_overall, cka_overall, ssm_overall)
        for cond in layers.CONDITIONS:
            if n_by_cond[cond] > 0:
                write_group_rows("condition", cond, n_by_cond[cond], cka_by_cond[cond], ssm_by_cond[cond])
        for split_name, n_img in n_by_split.items():
            if n_img > 0:
                write_group_rows("split", split_name, n_img, cka_by_split[split_name], ssm_by_split[split_name])
        for ref_key, n_img in n_by_ref.items():
            if n_img > 0:
                write_group_rows("ref_flag", ref_key, n_img, cka_by_ref[ref_key], ssm_by_ref[ref_key])


def save_heatmap(
    matrix: np.ndarray,
    layer_ids: list[int],
    title: str,
    out_path: Path,
    vmin: float = -0.2,
    vmax: float = 1.0,
) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 9.2))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("SegFormer stage")
    ax.set_ylabel("DINO layer")
    ax.set_xticks(np.arange(len(layers.STAGE_NAMES)))
    ax.set_xticklabels(layers.STAGE_NAMES)
    ax.set_yticks(np.arange(len(layer_ids)))
    ax.set_yticklabels([str(x) for x in layer_ids])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_best_layer_plot(
    layer_ids: list[int],
    best_by_cka: list[int],
    best_by_ssm: list[int],
    out_path: Path,
) -> None:
    x = np.arange(len(layers.STAGE_NAMES))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(x, best_by_cka, marker="o", linewidth=2.0, label="best by CKA")
    ax.plot(x, best_by_ssm, marker="s", linewidth=2.0, label="best by SSM")
    ax.set_xticks(x)
    ax.set_xticklabels(layers.STAGE_NAMES)
    ax.set_ylim(min(layer_ids) - 1, max(layer_ids) + 1)
    ax.set_ylabel("DINO layer")
    ax.set_title("Best-matching DINO layer per SegFormer stage")
    ax.grid(alpha=0.35, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_low_agreement_images(
    image_paths: list[str],
    image_scores: np.ndarray,
    out_dir: Path,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    if len(image_paths) == 0:
        return []
    ranked_indices = np.argsort(image_scores)[:top_k]
    selected: list[tuple[str, float]] = []
    for rank, image_idx in enumerate(ranked_indices, start=1):
        source_path = Path(image_paths[image_idx])
        score = float(image_scores[image_idx])
        selected.append((str(source_path), score))
        if not source_path.exists():
            continue
        img = Image.open(source_path).convert("RGB")
        w, h = img.size
        scale = min(720.0 / max(h, w), 1.0)
        if scale < 1.0:
            img = img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
        output_path = out_dir / f"low_agreement_{rank:02d}.png"
        img.save(output_path)
    return selected


def compute_group_means(
    sum_cka: np.ndarray,
    sum_ssm: np.ndarray,
    n_total: int,
    sum_cka_cond: dict[str, np.ndarray],
    sum_ssm_cond: dict[str, np.ndarray],
    n_cond: dict[str, int],
    sum_cka_split: dict[str, np.ndarray],
    sum_ssm_split: dict[str, np.ndarray],
    n_split: dict[str, int],
    sum_cka_ref: dict[str, np.ndarray],
    sum_ssm_ref: dict[str, np.ndarray],
    n_ref: dict[str, int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    cka_overall = sum_cka / max(n_total, 1)
    ssm_overall = sum_ssm / max(n_total, 1)
    cka_cond = {condition: (sum_cka_cond[condition] / max(n_cond[condition], 1)) for condition in layers.CONDITIONS}
    ssm_cond = {condition: (sum_ssm_cond[condition] / max(n_cond[condition], 1)) for condition in layers.CONDITIONS}
    cka_split = {split: (sum_cka_split[split] / max(n_split[split], 1)) for split in layers.SPLIT_DIRS}
    ssm_split = {split: (sum_ssm_split[split] / max(n_split[split], 1)) for split in layers.SPLIT_DIRS}
    cka_ref = {ref_key: (sum_cka_ref[ref_key] / max(n_ref[ref_key], 1)) for ref_key in ["non_ref", "ref"]}
    ssm_ref = {ref_key: (sum_ssm_ref[ref_key] / max(n_ref[ref_key], 1)) for ref_key in ["non_ref", "ref"]}
    return cka_overall, ssm_overall, cka_cond, ssm_cond, cka_split, ssm_split, cka_ref, ssm_ref


def compute_best_mapping(
    layer_ids: list[int],
    cka_overall: np.ndarray,
    ssm_overall: np.ndarray,
) -> tuple[list[int], list[float], list[int], list[float]]:
    best_cka_layer_by_stage: list[int] = []
    best_cka_score_by_stage: list[float] = []
    best_ssm_layer_by_stage: list[int] = []
    best_ssm_score_by_stage: list[float] = []
    for stage_idx in range(4):
        cka_layer_idx = int(np.argmax(cka_overall[:, stage_idx]))
        ssm_layer_idx = int(np.argmax(ssm_overall[:, stage_idx]))
        best_cka_layer_by_stage.append(layer_ids[cka_layer_idx])
        best_ssm_layer_by_stage.append(layer_ids[ssm_layer_idx])
        best_cka_score_by_stage.append(float(cka_overall[cka_layer_idx, stage_idx]))
        best_ssm_score_by_stage.append(float(ssm_overall[ssm_layer_idx, stage_idx]))
    return (
        best_cka_layer_by_stage,
        best_cka_score_by_stage,
        best_ssm_layer_by_stage,
        best_ssm_score_by_stage,
    )


def write_running_summary(
    out_path: Path,
    n_total: int,
    n_all: int,
    best_cka_layer_by_stage: list[int],
    best_cka_score_by_stage: list[float],
    best_ssm_layer_by_stage: list[int],
    best_ssm_score_by_stage: list[float],
) -> None:
    percent_complete = (100.0 * n_total / max(n_all, 1))
    lines = [
        "# DINO Layer ↔ SegFormer Stage Matching (RUNNING)",
        "",
        "- Status: running",
        f"- Processed: **{n_total}/{n_all}** ({percent_complete:.2f}%)",
        "- Streaming viz: `viz_stream/latest.png`",
        "",
        "## Current Best Layer Mapping",
        "| SegFormer Stage | Best DINO layer (CKA) | CKA | Best DINO layer (SSM) | SSM |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage_idx, stage in enumerate(layers.STAGE_NAMES):
        lines.append(
            f"| {stage} | {best_cka_layer_by_stage[stage_idx]} | {best_cka_score_by_stage[stage_idx]:.6f} "
            f"| {best_ssm_layer_by_stage[stage_idx]} | {best_ssm_score_by_stage[stage_idx]:.6f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _draw_anchor_dot(img_uint8: np.ndarray, px: int, py: int, r: int = 7) -> np.ndarray:
    overlay = Image.fromarray(img_uint8)
    draw = ImageDraw.Draw(overlay)
    draw.ellipse([(px - r, py - r), (px + r, py + r)], fill=(255, 0, 0), outline=(255, 255, 255), width=2)
    return np.asarray(overlay)


def build_anchor_points(viz_grid_size: int, anchor_mode: str, anchor_x: float, anchor_y: float) -> list[tuple[int, int]]:
    def _normalized_to_grid_coords(rx: float, ry: float) -> tuple[int, int]:
        gx = int(np.clip(round(rx * (viz_grid_size - 1)), 0, viz_grid_size - 1))
        gy = int(np.clip(round(ry * (viz_grid_size - 1)), 0, viz_grid_size - 1))
        return gy, gx

    if anchor_mode == "quadrant4":
        # Quadrant centers: (1/4,1/4), (3/4,1/4), (1/4,3/4), (3/4,3/4)
        return [
            _normalized_to_grid_coords(0.25, 0.25),
            _normalized_to_grid_coords(0.75, 0.25),
            _normalized_to_grid_coords(0.25, 0.75),
            _normalized_to_grid_coords(0.75, 0.75),
        ]
    return [_normalized_to_grid_coords(anchor_x, anchor_y)]


def _grid_to_pixel(gx: int, gy: int, w: int, h: int, grid_size: int) -> tuple[int, int]:
    px = round((gx + 0.5) * w / grid_size)
    py = round((gy + 0.5) * h / grid_size)
    px = int(np.clip(px, 0, w - 1))
    py = int(np.clip(py, 0, h - 1))
    return px, py


def save_input_anchor_overlay(
    out_path: Path,
    latest_path: Path,
    image_tensor: torch.Tensor,
    anchor_points: list[tuple[int, int]],
    viz_grid_size: int,
) -> None:
    img_uint8 = denormalize_image(image_tensor)
    h, w = img_uint8.shape[:2]
    img = Image.fromarray(img_uint8)
    draw = ImageDraw.Draw(img)
    for anchor_number, (gy, gx) in enumerate(anchor_points, start=1):
        px, py = _grid_to_pixel(gx=gx, gy=gy, w=w, h=h, grid_size=viz_grid_size)
        marked_image = _draw_anchor_dot(np.asarray(img), px=px, py=py, r=max(6, min(h, w) // 120))
        img = Image.fromarray(marked_image)
        draw = ImageDraw.Draw(img)
        draw.text((px + 10, py - 10), f"A{anchor_number} ({gy},{gx})", fill=(255, 0, 0))
    img.save(out_path)
    img.save(latest_path)


def save_token_similarity_panel_4x7(
    out_path: Path,
    latest_path: Path,
    stage_feats_one: list[torch.Tensor],
    layer_feats_one: list[torch.Tensor],
    layer_ids: list[int],
    viz_grid_size: int,
    anchor_gy_gx: tuple[int, int],
    anchor_label: str,
    image_path: str,
    n_total: int,
    n_all: int,
) -> None:
    gy, gx = anchor_gy_gx
    title = (
        f"Token similarity map (4x7) @ {n_total}/{n_all} | grid={viz_grid_size}x{viz_grid_size} | "
        f"{anchor_label}=({gy},{gx}) | {Path(image_path).name}"
    )
    fig = layers.plot_similarity_panel(
        stage_feats_one, layer_feats_one, layer_ids, viz_grid_size, anchor_gy_gx, title, stage_marker_size=22
    )
    try:
        fig.savefig(out_path, dpi=170)
        fig.savefig(latest_path, dpi=170)
    finally:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DINO layer <-> SegFormer stage match via CKA/SSM")
    parser.add_argument("--acdc_root", type=str, default="/mnt/d/ACDC")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "runs" / "dino_segformer_layer_match" / "run_all"),
    )
    parser.add_argument("--conditions", nargs="+", default=layers.CONDITIONS)
    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument(
        "--include_ref",
        dest="include_ref",
        action="store_true",
        help="Include *_ref splits.",
    )
    reference_group.add_argument(
        "--exclude_ref",
        dest="include_ref",
        action="store_false",
        help="Exclude *_ref splits.",
    )
    parser.set_defaults(include_ref=True)
    parser.add_argument("--resize_short", type=int, default=1072)
    parser.add_argument(
        "--square_crop_size",
        type=int,
        default=1072,
        help="Final fixed input size (HxW) fed to both SegFormer and DINO. 0 disables square crop.",
    )
    parser.add_argument("--pad_multiple", type=int, default=32)
    parser.add_argument("--grid_size", type=int, default=14)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--progress_log_every", type=int, default=200, help="Log progress every N images.")
    parser.add_argument("--snapshot_every", type=int, default=1000, help="Write running summary/results every N images.")
    parser.add_argument("--viz_every", type=int, default=200, help="Save token-map visualization every N images.")
    parser.add_argument(
        "--viz_grid_size",
        type=int,
        default=0,
        help="Set to 0 to use the native DINO token grid (e.g., 67 tokens per side for a 1072-pixel input).",
    )
    parser.add_argument("--viz_max", type=int, default=0, help="Max number of streaming visualizations (0=unlimited).")
    parser.add_argument(
        "--viz_anchor_mode",
        type=str,
        default="center",
        choices=["center", "quadrant4"],
        help="Use center for a single anchor at (anchor_x, anchor_y) or quadrant4 for one anchor at the center of each quadrant.",
    )
    parser.add_argument("--anchor_x", type=float, default=0.5, help="Anchor x ratio in [0,1] on token grid.")
    parser.add_argument("--anchor_y", type=float, default=0.5, help="Anchor y ratio in [0,1] on token grid.")
    parser.add_argument("--amp", action="store_true", help="Enable fp16 autocast on CUDA.")
    parser.add_argument(
        "--segformer_model",
        type=str,
        default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
    )
    parser.add_argument(
        "--dino_model",
        type=str,
        default="facebook/dinov3-vitl16-pretrain-lvd1689m",
    )
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.anchor_x = float(np.clip(args.anchor_x, 0.0, 1.0))
    args.anchor_y = float(np.clip(args.anchor_y, 0.0, 1.0))
    if int(args.square_crop_size) > 0 and int(args.square_crop_size) % 16 != 0:
        print(
            f"[Invalid input size] square_crop_size must be a multiple of 16 (got {args.square_crop_size}).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    layers.check_gpu_or_exit()

    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    qual_dir = output_dir / "qualitative"
    viz_dir = output_dir / "viz_stream"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    qual_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("dino_segformer_layer_match", output_dir / "eval.log")
    logger.info("Start DINO-SegFormer layer matching.")
    logger.info("Args: " + " ".join(f"{k}={v}" for k, v in vars(args).items()))

    acdc_root = Path(args.acdc_root)
    if not acdc_root.exists():
        logger.error(f"ACDC root not found: {acdc_root}")
        return 1

    items = layers.collect_acdc_images(
        acdc_root=acdc_root,
        conditions=args.conditions,
        include_ref=bool(args.include_ref),
    )
    if args.max_images > 0:
        items = items[: args.max_images]

    if len(items) == 0:
        logger.error("No ACDC images found.")
        return 1

    count_by_cond = {condition: 0 for condition in layers.CONDITIONS}
    count_by_split = {split: 0 for split in layers.SPLIT_DIRS}
    count_by_ref = {"non_ref": 0, "ref": 0}
    for item in items:
        count_by_cond[item.condition] += 1
        count_by_split[item.split_dir] += 1
        count_by_ref["ref" if item.is_ref else "non_ref"] += 1

    logger.info(f"Collected images: {len(items)}")
    logger.info("Condition counts: " + ", ".join(f"{k}={v}" for k, v in count_by_cond.items()))
    logger.info("Split-dir counts: " + ", ".join(f"{k}={v}" for k, v in count_by_split.items()))
    logger.info("Ref counts: " + ", ".join(f"{k}={v}" for k, v in count_by_ref.items()))
    n_all = len(items)

    dataset = ACDCAllImagesDataset(
        items=items,
        resize_short=args.resize_short,
        pad_multiple=args.pad_multiple,
        square_crop_size=args.square_crop_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda")
    segformer = SegFormerBackbone(model_name=args.segformer_model, num_classes=19).to(device)
    teacher = DinoTeacher(model_name=args.dino_model).to(device)
    segformer.eval()
    teacher.eval()

    sample_image = dataset[0]["image"].unsqueeze(0).to(device)
    layer_ids, sample_dino_feats = layers.extract_dino_layer_features(teacher, sample_image)
    num_layers = len(layer_ids)
    if num_layers <= 0:
        logger.error("No DINO layer features extracted.")
        return 1
    dino_native_grid = int(sample_dino_feats[0].shape[-1])
    viz_grid_size = int(args.viz_grid_size) if int(args.viz_grid_size) > 0 else dino_native_grid

    logger.info(f"DINO layers used: {layer_ids[0]}..{layer_ids[-1]} (count={num_layers})")
    logger.info(
        "Input tensor resolution (shared by SegFormer/DINO): %sx%s",
        int(sample_image.shape[-2]),
        int(sample_image.shape[-1]),
    )
    logger.info(
        "Grid settings: cka_ssm_grid=%dx%d, viz_grid=%dx%d (dino_native=%d)",
        int(args.grid_size),
        int(args.grid_size),
        viz_grid_size,
        viz_grid_size,
        dino_native_grid,
    )
    logger.info("Viz anchor mode: %s", args.viz_anchor_mode)
    del sample_image, sample_dino_feats

    sum_cka = np.zeros((num_layers, 4), dtype=np.float64)
    sum_ssm = np.zeros((num_layers, 4), dtype=np.float64)
    n_total = 0

    sum_cka_cond = {condition: np.zeros((num_layers, 4), dtype=np.float64) for condition in layers.CONDITIONS}
    sum_ssm_cond = {condition: np.zeros((num_layers, 4), dtype=np.float64) for condition in layers.CONDITIONS}
    n_cond = {condition: 0 for condition in layers.CONDITIONS}

    sum_cka_split = {split: np.zeros((num_layers, 4), dtype=np.float64) for split in layers.SPLIT_DIRS}
    sum_ssm_split = {split: np.zeros((num_layers, 4), dtype=np.float64) for split in layers.SPLIT_DIRS}
    n_split = {split: 0 for split in layers.SPLIT_DIRS}

    sum_cka_ref = {k: np.zeros((num_layers, 4), dtype=np.float64) for k in ["non_ref", "ref"]}
    sum_ssm_ref = {k: np.zeros((num_layers, 4), dtype=np.float64) for k in ["non_ref", "ref"]}
    n_ref = {k: 0 for k in ["non_ref", "ref"]}

    all_image_paths: list[str] = []
    all_image_pair_cka: list[np.ndarray] = []
    all_image_pair_ssm: list[np.ndarray] = []

    amp_enabled = bool(args.amp)
    amp_dtype = torch.float16
    started_at = time.time()
    last_log_n = 0
    last_snapshot_n = 0
    last_viz_n = 0
    viz_count = 0

    # Create early placeholders so artifacts are visible immediately.
    (output_dir / "results.csv").write_text(
        "group_type,group_name,num_images,dino_layer,segformer_stage,cka_mean,ssm_mean\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(
        f"# DINO Layer ↔ SegFormer Stage Matching (RUNNING)\n\n- Status: running\n- Processed: **0/{n_all}** (0.00%)\n",
        encoding="utf-8",
    )

    for batch in tqdm(loader, desc="Layer matching"):
        images = batch["image"].to(device, non_blocking=True)
        conditions = batch["condition"]
        split_dirs = batch["split_dir"]
        reference_flags = batch["is_ref"]
        paths = batch["path"]

        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=amp_dtype):
            segformer_features = segformer.forward_encoder(images)
            _, dino_features = layers.extract_dino_layer_features(teacher, images, strict_same_resolution=True)

        stage_tokens = [pool_tokens(feat.float(), args.grid_size) for feat in segformer_features]
        layer_tokens = [pool_tokens(feat.float(), args.grid_size) for feat in dino_features]
        stage_ssm = [[ssm_signature(tokens) for tokens in stage] for stage in stage_tokens]
        layer_ssm = [[ssm_signature(tokens) for tokens in layer] for layer in layer_tokens]

        for batch_idx in range(images.shape[0]):
            pair_cka = np.zeros((num_layers, 4), dtype=np.float64)
            pair_ssm = np.zeros((num_layers, 4), dtype=np.float64)

            for layer_idx in range(num_layers):
                dino_tokens = layer_tokens[layer_idx][batch_idx]
                dino_signature = layer_ssm[layer_idx][batch_idx]
                for stage_idx in range(4):
                    segformer_tokens = stage_tokens[stage_idx][batch_idx]
                    segformer_signature = stage_ssm[stage_idx][batch_idx]
                    cka_val = float(linear_cka(dino_tokens, segformer_tokens).item())
                    ssm_val = float(ssm_similarity(dino_signature, segformer_signature).item())
                    pair_cka[layer_idx, stage_idx] = cka_val
                    pair_ssm[layer_idx, stage_idx] = ssm_val

            condition = str(conditions[batch_idx])
            split_dir = str(split_dirs[batch_idx])
            ref_key = "ref" if int(reference_flags[batch_idx]) == 1 else "non_ref"

            sum_cka += pair_cka
            sum_ssm += pair_ssm
            n_total += 1

            if condition in sum_cka_cond:
                sum_cka_cond[condition] += pair_cka
                sum_ssm_cond[condition] += pair_ssm
                n_cond[condition] += 1

            if split_dir in sum_cka_split:
                sum_cka_split[split_dir] += pair_cka
                sum_ssm_split[split_dir] += pair_ssm
                n_split[split_dir] += 1

            sum_cka_ref[ref_key] += pair_cka
            sum_ssm_ref[ref_key] += pair_ssm
            n_ref[ref_key] += 1

            all_image_paths.append(str(paths[batch_idx]))
            all_image_pair_cka.append(pair_cka)
            all_image_pair_ssm.append(pair_ssm)

        if (args.progress_log_every > 0) and (n_total - last_log_n >= args.progress_log_every):
            elapsed = time.time() - started_at
            images_per_second = n_total / max(elapsed, 1e-6)
            remaining_images = max(n_all - n_total, 0)
            eta_sec = remaining_images / max(images_per_second, 1e-6)
            cka_now, ssm_now, _, _, _, _, _, _ = compute_group_means(
                sum_cka=sum_cka,
                sum_ssm=sum_ssm,
                n_total=n_total,
                sum_cka_cond=sum_cka_cond,
                sum_ssm_cond=sum_ssm_cond,
                n_cond=n_cond,
                sum_cka_split=sum_cka_split,
                sum_ssm_split=sum_ssm_split,
                n_split=n_split,
                sum_cka_ref=sum_cka_ref,
                sum_ssm_ref=sum_ssm_ref,
                n_ref=n_ref,
            )
            best_cka_now, _, best_ssm_now, _ = compute_best_mapping(layer_ids, cka_now, ssm_now)
            logger.info(
                "Progress: %d/%d (%.2f%%), %.2f img/s, ETA %.1f min, best(CKA)=%s, best(SSM)=%s",
                n_total,
                n_all,
                100.0 * n_total / max(n_all, 1),
                images_per_second,
                eta_sec / 60.0,
                ",".join(f"{stage_name}->{layer_id}" for stage_name, layer_id in zip(layers.STAGE_NAMES, best_cka_now)),
                ",".join(f"{stage_name}->{layer_id}" for stage_name, layer_id in zip(layers.STAGE_NAMES, best_ssm_now)),
            )
            last_log_n = n_total

        if (args.snapshot_every > 0) and (n_total - last_snapshot_n >= args.snapshot_every):
            (
                cka_now,
                ssm_now,
                cka_cond_now,
                ssm_cond_now,
                cka_split_now,
                ssm_split_now,
                cka_ref_now,
                ssm_ref_now,
            ) = compute_group_means(
                sum_cka=sum_cka,
                sum_ssm=sum_ssm,
                n_total=n_total,
                sum_cka_cond=sum_cka_cond,
                sum_ssm_cond=sum_ssm_cond,
                n_cond=n_cond,
                sum_cka_split=sum_cka_split,
                sum_ssm_split=sum_ssm_split,
                n_split=n_split,
                sum_cka_ref=sum_cka_ref,
                sum_ssm_ref=sum_ssm_ref,
                n_ref=n_ref,
            )
            (
                best_cka_now,
                best_cka_now_score,
                best_ssm_now,
                best_ssm_now_score,
            ) = compute_best_mapping(layer_ids, cka_now, ssm_now)
            write_results_csv(
                out_csv=output_dir / "results.csv",
                layer_ids=layer_ids,
                cka_overall=cka_now,
                ssm_overall=ssm_now,
                cka_by_cond=cka_cond_now,
                ssm_by_cond=ssm_cond_now,
                n_overall=n_total,
                n_by_cond=n_cond,
                cka_by_split=cka_split_now,
                ssm_by_split=ssm_split_now,
                n_by_split=n_split,
                cka_by_ref=cka_ref_now,
                ssm_by_ref=ssm_ref_now,
                n_by_ref=n_ref,
            )
            write_running_summary(
                out_path=output_dir / "summary.md",
                n_total=n_total,
                n_all=n_all,
                best_cka_layer_by_stage=best_cka_now,
                best_cka_score_by_stage=best_cka_now_score,
                best_ssm_layer_by_stage=best_ssm_now,
                best_ssm_score_by_stage=best_ssm_now_score,
            )
            logger.info("Snapshot saved: processed=%d/%d", n_total, n_all)
            last_snapshot_n = n_total

        need_viz = args.viz_every > 0 and (
            (viz_count == 0 and n_total > 0) or n_total - last_viz_n >= args.viz_every
        )
        if need_viz and (args.viz_max <= 0 or viz_count < args.viz_max):
            anchor_points = build_anchor_points(
                viz_grid_size=viz_grid_size,
                anchor_mode=str(args.viz_anchor_mode),
                anchor_x=float(args.anchor_x),
                anchor_y=float(args.anchor_y),
            )
            preview_idx = 0
            stage_feats_one = [segformer_features[stage_idx][preview_idx].float().detach() for stage_idx in range(4)]
            layer_feats_one = [dino_features[layer_idx][preview_idx].float().detach() for layer_idx in range(num_layers)]
            out_input = viz_dir / f"input_{n_total:06d}.png"
            latest_input = viz_dir / "latest_input_anchors.png"
            save_input_anchor_overlay(
                out_path=out_input,
                latest_path=latest_input,
                image_tensor=images[preview_idx].detach(),
                anchor_points=anchor_points,
                viz_grid_size=viz_grid_size,
            )
            saved_paths: list[str] = []
            for anchor_number, anchor in enumerate(anchor_points, start=1):
                out_viz = viz_dir / f"viz_{n_total:06d}_a{anchor_number}.png"
                latest_viz = viz_dir / f"latest_a{anchor_number}.png"
                save_token_similarity_panel_4x7(
                    out_path=out_viz,
                    latest_path=latest_viz,
                    stage_feats_one=stage_feats_one,
                    layer_feats_one=layer_feats_one,
                    layer_ids=layer_ids,
                    viz_grid_size=viz_grid_size,
                    anchor_gy_gx=anchor,
                    anchor_label=f"A{anchor_number}",
                    image_path=str(paths[preview_idx]),
                    n_total=n_total,
                    n_all=n_all,
                )
                saved_paths.append(str(out_viz))
            if len(anchor_points) > 0:
                shutil.copy2(viz_dir / "latest_a1.png", viz_dir / "latest.png")
            logger.info(
                "Viz saved: %d anchor panels, first=%s (latest -> %s, grid=%d, mode=%s)",
                len(anchor_points),
                saved_paths[0] if len(saved_paths) > 0 else "-",
                str(viz_dir / "latest.png"),
                viz_grid_size,
                args.viz_anchor_mode,
            )
            viz_count += 1
            last_viz_n = n_total

    cka_overall, ssm_overall, cka_cond, ssm_cond, cka_split, ssm_split, cka_ref, ssm_ref = compute_group_means(
        sum_cka=sum_cka,
        sum_ssm=sum_ssm,
        n_total=n_total,
        sum_cka_cond=sum_cka_cond,
        sum_ssm_cond=sum_ssm_cond,
        n_cond=n_cond,
        sum_cka_split=sum_cka_split,
        sum_ssm_split=sum_ssm_split,
        n_split=n_split,
        sum_cka_ref=sum_cka_ref,
        sum_ssm_ref=sum_ssm_ref,
        n_ref=n_ref,
    )

    (
        best_cka_layer_by_stage,
        best_cka_score_by_stage,
        best_ssm_layer_by_stage,
        best_ssm_score_by_stage,
    ) = compute_best_mapping(layer_ids, cka_overall, ssm_overall)

    # Per-image low-agreement cases (using CKA-best mapping).
    per_img_cka = np.stack(all_image_pair_cka, axis=0)  # [N, L, 4]
    per_img_ssm = np.stack(all_image_pair_ssm, axis=0)
    best_cka_idx = [layer_ids.index(layer_id) for layer_id in best_cka_layer_by_stage]
    image_scores = []
    for image_idx in range(per_img_cka.shape[0]):
        stage_scores = []
        for stage_idx in range(4):
            layer_idx = best_cka_idx[stage_idx]
            stage_scores.append(0.5 * per_img_cka[image_idx, layer_idx, stage_idx] + 0.5 * per_img_ssm[image_idx, layer_idx, stage_idx])
        image_scores.append(float(np.mean(stage_scores)))
    image_scores = np.asarray(image_scores, dtype=np.float64)
    low_cases = save_low_agreement_images(
        image_paths=all_image_paths,
        image_scores=image_scores,
        out_dir=qual_dir,
        top_k=3,
    )

    write_results_csv(
        out_csv=output_dir / "results.csv",
        layer_ids=layer_ids,
        cka_overall=cka_overall,
        ssm_overall=ssm_overall,
        cka_by_cond=cka_cond,
        ssm_by_cond=ssm_cond,
        n_overall=n_total,
        n_by_cond=n_cond,
        cka_by_split=cka_split,
        ssm_by_split=ssm_split,
        n_by_split=n_split,
        cka_by_ref=cka_ref,
        ssm_by_ref=ssm_ref,
        n_by_ref=n_ref,
    )

    save_heatmap(
        matrix=cka_overall,
        layer_ids=layer_ids,
        title=f"CKA (overall, N={n_total})",
        out_path=figure_dir / "cka_overall_heatmap.png",
        vmin=float(np.min(cka_overall) - 0.02),
        vmax=float(np.max(cka_overall) + 0.02),
    )
    save_heatmap(
        matrix=ssm_overall,
        layer_ids=layer_ids,
        title=f"SSM similarity (overall, N={n_total})",
        out_path=figure_dir / "ssm_overall_heatmap.png",
        vmin=float(np.min(ssm_overall) - 0.02),
        vmax=float(np.max(ssm_overall) + 0.02),
    )
    save_best_layer_plot(
        layer_ids=layer_ids,
        best_by_cka=best_cka_layer_by_stage,
        best_by_ssm=best_ssm_layer_by_stage,
        out_path=figure_dir / "best_layer_per_stage.png",
    )

    lines: list[str] = []
    lines.append("# DINO Layer ↔ SegFormer Stage Matching")
    lines.append("")
    lines.append("## Preprocessing / Rules")
    lines.append(f"- Dataset: `{acdc_root}`")
    lines.append(f"- Conditions: `{args.conditions}`")
    used_splits = layers.SPLIT_DIRS if bool(args.include_ref) else ["train", "val", "test"]
    lines.append("- Splits used: `" + ", ".join(used_splits) + "`")
    if int(args.square_crop_size) > 0:
        lines.append(
            f"- Resize/Crop: shorter side `{args.resize_short}` -> center crop `{args.square_crop_size}x{args.square_crop_size}` (same input for SegFormer and DINO)"
        )
    else:
        lines.append(
            f"- Resize/Padding: shorter side `{args.resize_short}` then pad to multiple of `{args.pad_multiple}` (same input for SegFormer and DINO)"
        )
    lines.append(f"- Token grid for CKA/SSM: `{args.grid_size}x{args.grid_size}`")
    lines.append("  - Downsample: adaptive average pooling, Upsample: nearest(copy, no interpolation)")
    lines.append(f"- Token grid for visualization: `{viz_grid_size}x{viz_grid_size}` (native DINO grid if `--viz_grid_size 0`)")
    lines.append("  - Downsample: adaptive average pooling, Upsample: nearest(copy, no interpolation)")
    lines.append("- Label mapping: N/A (feature similarity task, no semantic labels)")
    lines.append("")
    lines.append("## Token-Map Visualization Protocol")
    if str(args.viz_anchor_mode) == "quadrant4":
        lines.append("1. Select one anchor token at the center of each quadrant: `(1/4, 1/4)`, `(3/4, 1/4)`, `(1/4, 3/4)`, and `(3/4, 3/4)`.")
    else:
        lines.append("1. Select a single anchor token using the normalized grid coordinates `anchor_x` and `anchor_y`.")
    lines.append("   In `viz_stream/latest_input_anchors.png`, each anchor appears as a red dot labeled with its ID (A1, A2, ...) and coordinates.")
    lines.append("2. Compute cosine similarity, `cos(z_p, z_q)`, between the anchor token `z_p` and each token `z_q` in the same layer.")
    lines.append("3. Reshape the similarity vector to `[H_p, W_p]`, apply min-max normalization, and render the heatmap with the `viridis` colormap.")
    lines.append("4. Arrange the maps in a 4x7 panel. The left column shows SegFormer stages 1–4. The remaining six columns show the 24 DINO layers in a 4x6 grid.")
    lines.append("")
    lines.append("## Data Count")
    lines.append(f"- Total images: **{n_total}**")
    lines.append("- By condition: " + ", ".join(f"`{k}={v}`" for k, v in n_cond.items()))
    lines.append("- By split dir: " + ", ".join(f"`{k}={v}`" for k, v in n_split.items()))
    lines.append("- By ref flag: " + ", ".join(f"`{k}={v}`" for k, v in n_ref.items()))
    lines.append("")
    lines.append("## Best Layer Mapping")
    lines.append("| SegFormer Stage | Best DINO layer (CKA) | CKA | Best DINO layer (SSM) | SSM |")
    lines.append("|---|---:|---:|---:|---:|")
    for stage_idx, stage in enumerate(layers.STAGE_NAMES):
        lines.append(
            f"| {stage} | {best_cka_layer_by_stage[stage_idx]} | {best_cka_score_by_stage[stage_idx]:.6f} "
            f"| {best_ssm_layer_by_stage[stage_idx]} | {best_ssm_score_by_stage[stage_idx]:.6f} |"
        )
    lines.append("")
    lines.append("## Qualitative Low-Agreement Cases (Top 3)")
    if len(low_cases) == 0:
        lines.append("- No case available.")
    else:
        for case_number, (path, score) in enumerate(low_cases, start=1):
            lines.append(f"- Case {case_number}: score={score:.6f}, path=`{path}`")
    lines.append("")
    lines.append("## Figures")
    lines.append("- `figures/cka_overall_heatmap.png`")
    lines.append("- `figures/ssm_overall_heatmap.png`")
    lines.append("- `figures/best_layer_per_stage.png`")
    lines.append("- `viz_stream/latest_input_anchors.png` / `viz_stream/input_*.png` (input image with anchors marked in red)")
    lines.append("- `viz_stream/latest.png` (latest panel for anchor 1)")
    lines.append("- `viz_stream/latest_a1.png` ~ `viz_stream/latest_a4.png` (latest panel for each anchor)")
    lines.append("- `viz_stream/viz_*_a*.png` (snapshots saved at the configured interval)")
    lines.append("- `qualitative/low_agreement_01.png` ~ `qualitative/low_agreement_03.png`")
    lines.append("")
    lines.append("## Next Action (1)")
    lines.append(
        "- Run one training experiment with the best DINO layer fixed for each SegFormer stage. Give each stage its own weight in the feature alignment loss."
    )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info("Saved: summary.md, results.csv, eval.log")
    logger.info("Saved figures in: " + str(figure_dir))
    logger.info(
        "Best mapping (CKA): "
        + ", ".join(f"{stage_name}->{layer_id}" for stage_name, layer_id in zip(layers.STAGE_NAMES, best_cka_layer_by_stage))
    )
    logger.info(
        "Best mapping (SSM): "
        + ", ".join(f"{stage_name}->{layer_id}" for stage_name, layer_id in zip(layers.STAGE_NAMES, best_ssm_layer_by_stage))
    )
    logger.info("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
