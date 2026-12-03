"""Visualize anchor selection, teacher entropy, and changes to stage 3 features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from selo.cli._common import (
    add_model_arguments,
    add_projector_arguments,
    load_eval_model,
)
from selo.cli._visualization import draw_anchors
from selo.datasets import ACDCDataset
from selo.datasets.acdc import ACDCFullFrameDataset, denormalize_image
from selo.losses import LocalAffinityKLLoss
from selo.runtime import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description="SELO v0 minimal diagnostics")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--acdc_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--data_mode", type=str, default="train_aug", choices=["train_aug", "full_frame"],
                        help="train_aug: random crop/flip (like training); full_frame: eval-like resize+pad (no aug).")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle dataloader order (useful to sample across conditions).")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "delta"],
                        help="full: anchors+entropy+delta; delta: delta-only (fast, no DINO/affinity).")
    parser.add_argument("--conditions", nargs="+", default=["fog", "night", "rain", "snow"])
    parser.add_argument("--resize", type=int, default=1080)
    parser.add_argument("--crop_size", type=int, default=1072,
                        help="Only used when --data_mode train_aug. Set <=0 to disable crop.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10,
                        help="Number of batches to run. Set <=0 to run all images.")
    parser.add_argument("--save_anchors_n", type=int, default=10,
                        help="How many images to save anchor overlays for (full mode only). 0 disables saving.")
    parser.add_argument("--save_anchors_all", action="store_true",
                        help="Save anchor overlays for all images (ignores --save_anchors_n).")

    add_model_arguments(parser, hidden_ratio=1.0, scale=1.0)
    add_projector_arguments(parser)

    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--affinity_k", type=int, default=7)
    parser.add_argument("--affinity_tau", type=float, default=0.1)
    parser.add_argument("--affinity_anchors", type=int, default=512)
    parser.add_argument("--affinity_candidates", type=int, default=4096)
    parser.add_argument("--affinity_kcenter_top_m", type=int, default=1500)
    parser.add_argument("--affinity_per_image", type=int, default=1,
                        help="Set to 1 to select anchors independently for each image (recommended). Set to 0 to select shared anchors using the mean entropy across the batch.")

    parser.add_argument("--delta_p_low", type=float, default=0.0,
                        help="Lower percentile for delta-map normalization (values below become 0).")
    parser.add_argument("--delta_p_high", type=float, default=100.0,
                        help="Upper percentile for delta-map normalization (values above become 1).")
    parser.add_argument("--delta_gamma", type=float, default=1.0,
                        help="Gamma for delta-map intensity ( >1 emphasizes strong changes ).")
    parser.add_argument("--delta_alpha_max", type=float, default=0.90,
                        help="Max overlay alpha for delta-map (0..1).")
    parser.add_argument("--delta_base_dim", type=float, default=0.60,
                        help="Base image brightness multiplier under overlay (0..1).")

    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def save_heatmap_overlay(
    img_rgb: np.ndarray,
    heat: np.ndarray,
    out_path: Path,
    *,
    base_dim: float = 0.60,
    alpha_max: float = 0.90,
    gamma: float = 1.5,
):
    # heat: [H,W] in [0,1]
    intensity = np.clip(heat, 0.0, 1.0)
    if gamma != 1.0:
        # gamma>1 : suppress weak changes, emphasize strong ones
        intensity = np.power(intensity, float(gamma))

    base = img_rgb.astype(np.float32) * float(base_dim)
    overlay = np.zeros_like(base, dtype=np.float32)
    overlay[..., 0] = 255.0  # red

    alpha = (intensity * float(alpha_max)).astype(np.float32)[..., None]  # [H,W,1]
    blended_image = (base * (1.0 - alpha) + overlay * alpha).clip(0, 255).astype(np.uint8)
    Image.fromarray(blended_image).save(out_path)


def main():
    args = parse_args()
    device = resolve_device(args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "delta").mkdir(parents=True, exist_ok=True)
    save_anchors = (args.mode == "full") and (args.save_anchors_all or (int(args.save_anchors_n) > 0))
    save_anchors_limit = None if args.save_anchors_all else int(args.save_anchors_n)
    if save_anchors:
        (output_dir / "anchors").mkdir(parents=True, exist_ok=True)

    dataset_args = {
        "root": args.acdc_root, "split": args.split, "conditions": args.conditions, "resize": args.resize,
    }
    if args.data_mode == "full_frame":
        dataset = ACDCFullFrameDataset(**dataset_args)
    else:
        crop_size = (args.crop_size, args.crop_size) if args.crop_size > 0 else None
        dataset = ACDCDataset(**dataset_args, crop_size=crop_size)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle or args.data_mode == "train_aug",
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model, _, _ = load_eval_model(args, device)

    loss_fn = None
    if args.mode == "full":
        loss_fn = LocalAffinityKLLoss(
            k=args.affinity_k,
            tau=args.affinity_tau,
            anchors=args.affinity_anchors,
            candidates=args.affinity_candidates,
            kcenter_top_m=int(args.affinity_kcenter_top_m),
            per_image=(int(args.affinity_per_image) > 0),
        )

    candidate_entropy_batches = []
    selected_entropy_batches = []
    saved_anchor_images = 0
    image_count = 0

    for batch_index, batch in enumerate(loader):
        if int(args.steps) > 0 and batch_index >= int(args.steps):
            break
        images = batch["image"].to(device)
        paths = batch["path"]
        conditions = batch.get("condition", ["unknown"] * int(images.shape[0]))
        batch_size, _channels, input_height, input_width = images.shape

        selected_anchors = None
        with torch.no_grad():
            outputs = model(images, use_dino=loss_fn is not None, compute_logits=False)
            if loss_fn is not None:
                projected_features = model.stage3_proj(outputs["stage3_adapt"])
                _, _, affinity_debug = loss_fn(
                    projected_features, outputs["dino_feat"], return_debug=True
                )
                candidate_entropy_batches.append(affinity_debug["candidate_ent"].numpy())
                selected_entropy_batches.append(affinity_debug["selected_ent"].numpy())
                if save_anchors and (save_anchors_limit is None or saved_anchor_images < save_anchors_limit):
                    selected_anchors = affinity_debug["selected_anchors"].numpy()

        # Upsample the channel-averaged absolute change in stage 3 features.
        with torch.no_grad():
            raw_features = outputs["stage3_raw"].float()
            adapted_features = outputs["stage3_adapt"].float()
            delta = (adapted_features - raw_features).abs().mean(dim=1, keepdim=True)  # [B,1,H,W]
            upsampled_delta = F.interpolate(
                delta, size=(input_height, input_width), mode="bilinear", align_corners=False
            )
            # Percentile normalize per-image to make changes easier to see.
            delta_maps = upsampled_delta.squeeze(1).detach().float().cpu().numpy()  # [B,H,W]
            normalized_maps = []
            for image_index in range(batch_size):
                delta_map = delta_maps[image_index]
                lower_bound = np.percentile(delta_map, float(args.delta_p_low))
                upper_bound = np.percentile(delta_map, float(args.delta_p_high))
                if (
                    not np.isfinite(lower_bound)
                    or not np.isfinite(upper_bound)
                    or (upper_bound - lower_bound) <= 1e-12
                ):
                    normalized_delta = np.zeros_like(delta_map, dtype=np.float32)
                else:
                    normalized_delta = np.clip(
                        (delta_map - lower_bound) / (upper_bound - lower_bound), 0.0, 1.0
                    ).astype(np.float32)
                normalized_maps.append(normalized_delta)
            normalized_maps = np.stack(normalized_maps, axis=0)

        for image_index in range(batch_size):
            rgb_image = denormalize_image(images[image_index])
            name = Path(paths[image_index]).name
            condition = conditions[image_index] if isinstance(conditions, (list, tuple)) else str(conditions)
            condition_dir = output_dir / "delta" / str(condition)
            condition_dir.mkdir(parents=True, exist_ok=True)
            save_heatmap_overlay(
                rgb_image,
                normalized_maps[image_index],
                condition_dir / f"{image_count:06d}_{name}",
                base_dim=float(args.delta_base_dim),
                alpha_max=float(args.delta_alpha_max),
                gamma=float(args.delta_gamma),
            )
            if selected_anchors is not None and (
                save_anchors_limit is None or saved_anchor_images < int(save_anchors_limit)
            ):
                anchor_dir = output_dir / "anchors" / str(condition)
                anchor_dir.mkdir(parents=True, exist_ok=True)
                overlay = draw_anchors(rgb_image, selected_anchors[image_index], affinity_debug["hw"])
                overlay.save(anchor_dir / f"{image_count:06d}_{name}")
                saved_anchor_images += 1
            image_count += 1

    if args.mode != "full":
        return

    candidate_entropies = (
        np.concatenate(candidate_entropy_batches, axis=0)
        if candidate_entropy_batches
        else np.array([], dtype=np.float32)
    )
    selected_entropies = (
        np.concatenate(selected_entropy_batches, axis=0)
        if selected_entropy_batches
        else np.array([], dtype=np.float32)
    )
    np.savetxt(output_dir / "teacher_entropy_candidates.csv", candidate_entropies, delimiter=",")
    np.savetxt(output_dir / "teacher_entropy_selected.csv", selected_entropies, delimiter=",")

    try:
        import matplotlib
    except ImportError:
        return

    try:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 4))
        if candidate_entropies.size:
            plt.hist(candidate_entropies, bins=50, alpha=0.5, label="candidates", density=True)
        if selected_entropies.size:
            plt.hist(selected_entropies, bins=50, alpha=0.7, label="selected", density=True)
        plt.xlabel("teacher entropy")
        plt.ylabel("density")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "teacher_entropy_hist.png", dpi=160)
        plt.close()
    except (OSError, ValueError) as exc:
        print(f"Could not save entropy histogram: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
