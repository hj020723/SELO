"""Shared ACDC preprocessing, layer extraction and anchor visualizations."""

from __future__ import annotations

import io
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw

from selo.datasets.acdc import normalize_image
from selo.models.dino_teacher import DinoTeacher
from selo.models.segformer_backbone import SegFormerBackbone

CONDITIONS = ["fog", "night", "rain", "snow"]
SPLIT_DIRS = ["train", "val", "test", "train_ref", "val_ref", "test_ref"]
STAGE_NAMES = ["stage1", "stage2", "stage3", "stage4"]


@dataclass(frozen=True)
class ImageItem:
    path: Path
    condition: str
    split_dir: str
    is_ref: bool


def find_rgb_base(acdc_root: Path) -> Path:
    candidates = [
        acdc_root / "rgb_anon_trainvaltest" / "rgb_anon",
        acdc_root / "rgb_anon",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for path in acdc_root.rglob("rgb_anon"):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"rgb_anon base not found under: {acdc_root}")


def collect_acdc_images(
    acdc_root: Path,
    conditions: Iterable[str],
    include_ref: bool,
) -> list[ImageItem]:
    rgb_base = find_rgb_base(acdc_root)
    items: list[ImageItem] = []
    for cond in conditions:
        for split_dir in SPLIT_DIRS:
            is_ref = split_dir.endswith("_ref")
            if is_ref and not include_ref:
                continue
            folder = rgb_base / cond / split_dir
            if not folder.exists():
                continue
            pattern = "*_rgb_ref_anon.png" if is_ref else "*_rgb_anon.png"
            for path in sorted(folder.rglob(pattern)):
                items.append(
                    ImageItem(
                        path=path,
                        condition=cond,
                        split_dir=split_dir,
                        is_ref=is_ref,
                    )
                )
    return items


def check_gpu_or_exit(retry: int = 1, retry_sleep_sec: float = 0.0) -> None:
    try:
        smi_result = subprocess.run(["nvidia-smi"], check=True, text=True, capture_output=True)
        line = smi_result.stdout.splitlines()[0] if smi_result.stdout else "nvidia-smi OK"
        print(f"[GPU check] {line}")
    except (OSError, subprocess.SubprocessError) as exc:
        print("[GPU check failed] Could not run nvidia-smi.", file=sys.stderr)
        print(f"Error: {exc}", file=sys.stderr)
        print("Run these commands to check GPU availability:", file=sys.stderr)
        print("  nvidia-smi", file=sys.stderr)
        print('  python -c "import torch; print(torch.cuda.is_available())"', file=sys.stderr)
        raise SystemExit(1)

    for attempt in range(1, max(retry, 1) + 1):
        if torch.cuda.is_available():
            print(f"[GPU check] torch.cuda.is_available() == True (try {attempt}/{retry})")
            return
        print(f"[GPU check] torch.cuda.is_available() == False (try {attempt}/{retry})")
        if attempt < retry:
            time.sleep(max(retry_sleep_sec, 0.0))

    print("[GPU check failed] Check the NVIDIA driver and CUDA support in PyTorch.", file=sys.stderr)
    raise SystemExit(1)


def load_resized_image(
    path: Path,
    resize_short: int,
    square_crop_size: int,
    pad_multiple: int,
) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    w, h = image.size
    if h < w:
        new_h = resize_short
        new_w = round(w * resize_short / h)
    else:
        new_w = resize_short
        new_h = round(h * resize_short / w)
    image = image.resize((new_w, new_h), Image.BILINEAR)

    if square_crop_size > 0:
        target = square_crop_size
        if new_h < target or new_w < target:
            pad_h = max(target - new_h, 0)
            pad_w = max(target - new_w, 0)
            image = TF.pad(image, [0, 0, pad_w, pad_h], padding_mode="reflect")
            new_h += pad_h
            new_w += pad_w
        top = max((new_h - target) // 2, 0)
        left = max((new_w - target) // 2, 0)
        image = TF.crop(image, top, left, target, target)
    else:
        pad_h = (pad_multiple - (new_h % pad_multiple)) % pad_multiple
        pad_w = (pad_multiple - (new_w % pad_multiple)) % pad_multiple
        if pad_h > 0 or pad_w > 0:
            image = TF.pad(image, [0, 0, pad_w, pad_h], padding_mode="reflect")

    return image


def load_preprocessed_image(
    path: Path,
    resize_short: int,
    square_crop_size: int,
    pad_multiple: int,
) -> tuple[torch.Tensor, np.ndarray]:
    image = load_resized_image(path, resize_short, square_crop_size, pad_multiple)
    return normalize_image(image), np.asarray(image, dtype=np.uint8)


@torch.no_grad()
def extract_dino_layer_features(
    teacher: DinoTeacher,
    x: torch.Tensor,
    strict_same_resolution: bool = True,
) -> tuple[list[int], list[torch.Tensor]]:
    x_aligned, h_aligned, w_aligned = teacher._align_to_patch(x, mode="resize")
    if strict_same_resolution and (h_aligned != x.shape[-2] or w_aligned != x.shape[-1]):
        raise RuntimeError(
            "DINO alignment changed input resolution. "
            f"input={tuple(x.shape[-2:])}, aligned={(h_aligned, w_aligned)}. "
            "Use an input size divisible by DINO patch size."
        )
    grid_height = h_aligned // teacher.patch_size
    grid_width = w_aligned // teacher.patch_size
    patch_count = grid_height * grid_width

    model_output = teacher.dino(
        pixel_values=x_aligned,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden_states = model_output.hidden_states  # embeddings + all blocks

    layer_ids: list[int] = []
    layer_features: list[torch.Tensor] = []
    for layer_idx in range(1, len(hidden_states)):  # skip embedding output(0)
        layer_state = hidden_states[layer_idx]
        seq_len = layer_state.shape[1]
        prefix_count = seq_len - patch_count
        if prefix_count < 0:
            raise RuntimeError(
                f"DINO token length mismatch: seq_len={seq_len}, expected={patch_count}, layer={layer_idx}"
            )
        if prefix_count != teacher.num_prefix_tokens:
            raise RuntimeError(
                "DINO prefix token mismatch: "
                f"layer={layer_idx}, seq_len={seq_len}, expected_patches={patch_count}, "
                f"prefix={prefix_count}, cfg_prefix={teacher.num_prefix_tokens}"
            )
        tokens = layer_state[:, prefix_count:, :]  # [B, grid_height * grid_width, D]
        feature_map = tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], grid_height, grid_width
        )
        layer_ids.append(layer_idx)
        layer_features.append(feature_map)

    return layer_ids, layer_features


def resize_feature_to_grid(feat: torch.Tensor, grid_size: int) -> torch.Tensor:
    h, w = int(feat.shape[-2]), int(feat.shape[-1])
    if h == grid_size and w == grid_size:
        return feat
    if h >= grid_size and w >= grid_size:
        return F.adaptive_avg_pool2d(feat, output_size=(grid_size, grid_size))
    return F.interpolate(feat, size=(grid_size, grid_size), mode="nearest")


def tokens_from_feature_for_viz(feat_3d: torch.Tensor, viz_grid_size: int) -> torch.Tensor:
    resized = resize_feature_to_grid(feat_3d.unsqueeze(0), viz_grid_size).squeeze(0)
    return resized.flatten(1).transpose(0, 1).contiguous()


def token_cosine_map(tokens: torch.Tensor, anchor_idx: int, grid_size: int) -> np.ndarray:
    normalized_tokens = F.normalize(tokens.float(), dim=1)
    anchor = normalized_tokens[anchor_idx : anchor_idx + 1]
    similarity = (normalized_tokens @ anchor.transpose(0, 1)).squeeze(1).reshape(grid_size, grid_size)
    similarity_map = similarity.detach().cpu().numpy()
    vmin, vmax = float(similarity_map.min()), float(similarity_map.max())
    if vmax - vmin > 1e-8:
        similarity_map = (similarity_map - vmin) / (vmax - vmin)
    else:
        similarity_map = np.zeros_like(similarity_map, dtype=np.float32)
    return similarity_map


def pixel_to_grid(px: float, py: float, w: int, h: int, grid: int) -> tuple[int, int]:
    gx = int(np.clip(np.floor(px * grid / max(w, 1)), 0, grid - 1))
    gy = int(np.clip(np.floor(py * grid / max(h, 1)), 0, grid - 1))
    return gy, gx


def draw_anchor_overlay(
    image_uint8: np.ndarray, anchors_px: list[tuple[int, int]], labels: list[str]
) -> np.ndarray:
    overlay = Image.fromarray(image_uint8.copy())
    draw = ImageDraw.Draw(overlay)
    h, w = image_uint8.shape[:2]
    radius = max(6, min(h, w) // 120)
    for (px, py), label in zip(anchors_px, labels):
        draw.ellipse(
            [(px - radius, py - radius), (px + radius, py + radius)],
            fill=(255, 0, 0),
            outline=(255, 255, 255),
            width=2,
        )
        draw.text((px + 10, py - 10), label, fill=(255, 0, 0))
    return np.asarray(overlay)


@torch.no_grad()
def extract_image_features(
    image_tensor: torch.Tensor,
    segformer: SegFormerBackbone,
    teacher: DinoTeacher,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[list[int], list[torch.Tensor], list[torch.Tensor]]:
    image_batch = image_tensor.unsqueeze(0).to(device)
    with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
        stages = segformer.forward_encoder(image_batch)
        layer_ids, layers = extract_dino_layer_features(teacher, image_batch)
    return layer_ids, [stage[0].float() for stage in stages], [layer[0].float() for layer in layers]


def plot_similarity_panel(
    stage_feats_one: list[torch.Tensor],
    layer_feats_one: list[torch.Tensor],
    layer_ids: list[int],
    viz_grid_size: int,
    anchor_gy_gx: tuple[int, int],
    title: str,
    *,
    panel_cell_inches: float | None = None,
    stage_marker_size: int = 24,
):
    # The desktop picker selects its GUI backend at startup.
    import matplotlib.pyplot as plt

    gy, gx = anchor_gy_gx
    anchor_idx = gy * viz_grid_size + gx

    def similarity_map(feature: torch.Tensor) -> np.ndarray:
        tokens = tokens_from_feature_for_viz(feature, viz_grid_size)
        return token_cosine_map(tokens, anchor_idx, viz_grid_size)

    n_rows = len(STAGE_NAMES)
    n_dino_cols = int(np.ceil(len(layer_ids) / n_rows))
    n_cols = 1 + n_dino_cols
    if panel_cell_inches is None:
        cell_width, cell_height, font_size = 3.0, 2.8, 9
    else:
        cell_width, cell_height, font_size = panel_cell_inches, panel_cell_inches - 0.15, 12
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(cell_width * n_cols, cell_height * n_rows), squeeze=False
    )

    def draw_map(ax, values, label, marker_size):
        ax.imshow(values, cmap="viridis", vmin=0.0, vmax=1.0)
        ax.scatter([gx], [gy], c="red", s=marker_size, marker="o")
        ax.set_title(label, fontsize=font_size)
        ax.axis("off")

    for row, name in enumerate(STAGE_NAMES):
        draw_map(axes[row, 0], similarity_map(stage_feats_one[row]), f"Seg {name}", stage_marker_size)
        for col in range(n_dino_cols):
            layer_idx = row * n_dino_cols + col
            if layer_idx < len(layer_ids):
                values = similarity_map(layer_feats_one[layer_idx])
                label = f"DINO L{layer_ids[layer_idx]}"
            else:
                values = np.zeros((viz_grid_size, viz_grid_size), dtype=np.float32)
                label = "-"
            draw_map(axes[row, col + 1], values, label, 16)

    fig.suptitle(title, fontsize=font_size + 1)
    fig.tight_layout(rect=None if panel_cell_inches is None else [0.0, 0.0, 1.0, 0.97])
    return fig


def render_panel_4x7(
    stage_feats_one: list[torch.Tensor],
    layer_feats_one: list[torch.Tensor],
    layer_ids: list[int],
    viz_grid_size: int,
    anchor_gy_gx: tuple[int, int],
    image_name: str,
    click_idx: int,
    panel_cell_inches: float | None = None,
    panel_dpi: int = 170,
    *,
    out_path: Path | None = None,
) -> np.ndarray | None:
    import matplotlib.pyplot as plt

    gy, gx = anchor_gy_gx
    title = f"Click#{click_idx} | grid={viz_grid_size}x{viz_grid_size} | anchor=({gy},{gx}) | {image_name}"
    fig = plot_similarity_panel(
        stage_feats_one,
        layer_feats_one,
        layer_ids,
        viz_grid_size,
        anchor_gy_gx,
        title,
        panel_cell_inches=panel_cell_inches,
    )
    try:
        if out_path is not None:
            fig.savefig(out_path, dpi=panel_dpi)
            return None
        with io.BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=panel_dpi)
            buffer.seek(0)
            return np.asarray(Image.open(buffer).convert("RGB"))
    finally:
        plt.close(fig)
