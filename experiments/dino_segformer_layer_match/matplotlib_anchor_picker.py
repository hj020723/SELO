#!/usr/bin/env python3
"""Interactive anchor picker: click on input image, then render 4x7 token-sim panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

from selo.models.dino_teacher import DinoTeacher
from selo.models.segformer_backbone import SegFormerBackbone

if __package__:
    from . import layer_utils as layers
else:
    import layer_utils as layers


def setup_matplotlib(no_gui: bool):
    if no_gui:
        matplotlib.use("Agg", force=True)
    else:
        for backend in ("TkAgg", "QtAgg", "Qt5Agg"):
            try:
                matplotlib.use(backend, force=True)
            except (ImportError, RuntimeError, ValueError) as exc:
                last_error = exc
            else:
                break
        else:
            raise RuntimeError(
                "No GUI backend is available. "
                "Use --no_gui on a headless system, or run the picker on a machine with a graphical display."
            ) from last_error
    import matplotlib.pyplot as plt
    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive anchor picker for 4x7 token similarity panel")
    parser.add_argument("--acdc_root", type=str, default="/mnt/d/ACDC")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "runs" / "dino_segformer_layer_match" / "interactive_picker"),
    )
    parser.add_argument("--condition", type=str, default="night", choices=layers.CONDITIONS)
    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument("--include_ref", dest="include_ref", action="store_true")
    reference_group.add_argument("--exclude_ref", dest="include_ref", action="store_false")
    parser.set_defaults(include_ref=False)
    parser.add_argument("--image_path", type=str, default="", help="Optional explicit image path.")
    parser.add_argument("--image_index", type=int, default=0, help="Index inside collected image list.")
    parser.add_argument("--resize_short", type=int, default=1072)
    parser.add_argument("--square_crop_size", type=int, default=1072)
    parser.add_argument("--pad_multiple", type=int, default=32)
    parser.add_argument("--viz_grid_size", type=int, default=67)
    parser.add_argument("--segformer_model", type=str, default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    parser.add_argument("--dino_model", type=str, default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--gpu_retry", type=int, default=8)
    parser.add_argument("--gpu_retry_sleep_sec", type=float, default=2.0)
    parser.add_argument("--no_gui", action="store_true", help="No GUI: one-shot panel by anchor_x/anchor_y.")
    parser.add_argument("--anchor_x", type=float, default=0.5)
    parser.add_argument("--anchor_y", type=float, default=0.5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        plt = setup_matplotlib(no_gui=bool(args.no_gui))
    except (ImportError, RuntimeError, ValueError) as exc:
        print(f"[Error] Could not initialize the Matplotlib backend: {exc}", file=sys.stderr)
        return 1

    layers.check_gpu_or_exit(retry=int(args.gpu_retry), retry_sleep_sec=float(args.gpu_retry_sleep_sec))

    out_dir = Path(args.output_dir)
    viz_dir = out_dir / "viz_stream"
    viz_dir.mkdir(parents=True, exist_ok=True)

    if args.image_path:
        image_path = Path(args.image_path)
        if not image_path.exists():
            print(f"[Error] Image file not found: {image_path}", file=sys.stderr)
            return 1
    else:
        items = layers.collect_acdc_images(Path(args.acdc_root), conditions=[args.condition], include_ref=bool(args.include_ref))
        if len(items) == 0:
            print("[Error] No matching images found.", file=sys.stderr)
            return 1
        if args.image_index < 0 or args.image_index >= len(items):
            print(f"[Error] Image index out of range: {args.image_index} (0..{len(items)-1})", file=sys.stderr)
            return 1
        image_path = items[args.image_index].path

    print(f"[interactive] selected image: {image_path}")

    image_tensor, image_uint8 = layers.load_preprocessed_image(
        image_path,
        resize_short=int(args.resize_short),
        square_crop_size=int(args.square_crop_size),
        pad_multiple=int(args.pad_multiple),
    )
    h, w = image_uint8.shape[:2]
    print(f"[interactive] preprocessed image size: {h}x{w}")

    device = torch.device("cuda")
    segformer = SegFormerBackbone(model_name=args.segformer_model, num_classes=19).to(device).eval()
    teacher = DinoTeacher(model_name=args.dino_model).to(device).eval()

    layer_ids, stage_feats_one, layer_feats_one = layers.extract_image_features(
        image_tensor, segformer, teacher, device, bool(args.amp)
    )

    print(f"[interactive] dino layers: {layer_ids[0]}..{layer_ids[-1]} (count={len(layer_ids)})")
    print(f"[interactive] viz grid: {args.viz_grid_size}x{args.viz_grid_size}")
    print("[interactive] Click the input image to display a 4x7 panel and save it as panel_click_*.png.")
    print("[interactive] Press q or Esc in the input window to quit.")

    if args.no_gui:
        gx = int(np.clip(round(float(args.anchor_x) * (int(args.viz_grid_size) - 1)), 0, int(args.viz_grid_size) - 1))
        gy = int(np.clip(round(float(args.anchor_y) * (int(args.viz_grid_size) - 1)), 0, int(args.viz_grid_size) - 1))
        panel_path = viz_dir / "panel_click_001.png"
        layers.render_panel_4x7(
            out_path=panel_path,
            stage_feats_one=stage_feats_one,
            layer_feats_one=layer_feats_one,
            layer_ids=layer_ids,
            viz_grid_size=int(args.viz_grid_size),
            anchor_gy_gx=(gy, gx),
            image_name=image_path.name,
            click_idx=1,
        )
        px = int(np.clip(round((gx + 0.5) * w / int(args.viz_grid_size)), 0, w - 1))
        py = int(np.clip(round((gy + 0.5) * h / int(args.viz_grid_size)), 0, h - 1))
        overlay = layers.draw_anchor_overlay(image_uint8, anchors_px=[(px, py)], labels=[f"A1 ({gy},{gx})"])
        Image.fromarray(overlay).save(viz_dir / "latest_input_anchors.png")
        print(f"[interactive] saved: {panel_path}")
        return 0

    state = {
        "anchors_px": [],
        "anchors_grid": [],
        "click_count": 0,
        "panel_fig": None,
        "panel_ax": None,
    }

    input_fig, input_ax = plt.subplots(figsize=(7.0, 7.0))
    input_ax.imshow(image_uint8)
    input_ax.set_title("Input image: click anchor points (press q/Esc to quit)")
    input_ax.axis("off")

    def on_image_click(event):
        if event.inaxes != input_ax or event.xdata is None or event.ydata is None:
            return
        px = int(np.clip(round(float(event.xdata)), 0, w - 1))
        py = int(np.clip(round(float(event.ydata)), 0, h - 1))
        gy, gx = layers.pixel_to_grid(px=px, py=py, w=w, h=h, grid=int(args.viz_grid_size))

        state["click_count"] += 1
        click_idx = int(state["click_count"])
        state["anchors_px"].append((px, py))
        state["anchors_grid"].append((gy, gx))
        labels = [f"A{anchor_idx+1} ({grid_point[0]},{grid_point[1]})" for anchor_idx, grid_point in enumerate(state["anchors_grid"])]

        overlay = layers.draw_anchor_overlay(image_uint8, anchors_px=state["anchors_px"], labels=labels)
        input_ax.clear()
        input_ax.imshow(overlay)
        input_ax.set_title(f"Input image | clicks={click_idx} (q/Esc to quit)")
        input_ax.axis("off")
        input_fig.canvas.draw_idle()

        out_panel = viz_dir / f"panel_click_{click_idx:03d}_g{gy:02d}_{gx:02d}.png"
        layers.render_panel_4x7(
            out_path=out_panel,
            stage_feats_one=stage_feats_one,
            layer_feats_one=layer_feats_one,
            layer_ids=layer_ids,
            viz_grid_size=int(args.viz_grid_size),
            anchor_gy_gx=(gy, gx),
            image_name=image_path.name,
            click_idx=click_idx,
        )
        Image.fromarray(overlay).save(viz_dir / f"input_click_{click_idx:03d}.png")
        Image.fromarray(overlay).save(viz_dir / "latest_input_anchors.png")

        panel_img = np.asarray(Image.open(out_panel))
        if state["panel_fig"] is None:
            panel_fig, panel_ax = plt.subplots(figsize=(15.0, 8.2))
            state["panel_fig"] = panel_fig
            state["panel_ax"] = panel_ax
        panel_ax = state["panel_ax"]
        panel_ax.clear()
        panel_ax.imshow(panel_img)
        panel_ax.axis("off")
        panel_ax.set_title(f"4x7 panel | click={click_idx} | anchor=({gy},{gx})")
        state["panel_fig"].canvas.draw_idle()
        state["panel_fig"].show()

        Image.fromarray(panel_img).save(viz_dir / "latest_panel.png")
        print(
            f"[interactive] click={click_idx}, pixel=({px},{py}), grid=({gy},{gx}), "
            f"saved={out_panel.name}"
        )

    def on_key_press(event):
        if event.key in ("q", "escape"):
            plt.close("all")

    input_fig.canvas.mpl_connect("button_press_event", on_image_click)
    input_fig.canvas.mpl_connect("key_press_event", on_key_press)
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())