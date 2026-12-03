#!/usr/bin/env python3
"""Gradio-based browser UI: file sweep + anchor click -> 4x7 panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from selo.models.dino_teacher import DinoTeacher
from selo.models.segformer_backbone import SegFormerBackbone

matplotlib.use("Agg")

if __package__:
    from . import layer_utils as layers
else:
    import layer_utils as layers


APP_CSS = """
html, body {
  margin: 0;
  padding: 0;
  height: 100%;
}
.gradio-container {
  max-width: 100% !important;
  width: 100% !important;
  padding: 8px 12px !important;
}
#main_row {
  min-height: calc(100vh - 96px);
}
#left_col, #right_col {
  min-height: calc(100vh - 112px);
}
#file_picker {
  min-height: 32vh;
  max-height: 40vh;
  overflow: auto;
}
#input_img {
  min-height: 46vh;
}
#panel_img {
  min-height: calc(100vh - 140px);
}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio anchor picker app")
    parser.add_argument("--acdc_root", type=str, default="/mnt/d/ACDC")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "runs" / "dino_segformer_layer_match" / "gradio_picker"),
    )
    parser.add_argument("--condition", type=str, default="night", choices=layers.CONDITIONS)
    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument("--include_ref", dest="include_ref", action="store_true")
    reference_group.add_argument("--exclude_ref", dest="include_ref", action="store_false")
    parser.set_defaults(include_ref=False)
    parser.add_argument("--browse_root", type=str, default="")
    parser.add_argument("--image_index", type=int, default=0)
    parser.add_argument("--resize_short", type=int, default=1072)
    parser.add_argument("--square_crop_size", type=int, default=1072)
    parser.add_argument("--pad_multiple", type=int, default=32)
    parser.add_argument("--viz_grid_size", type=int, default=67)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--segformer_model", type=str, default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    parser.add_argument("--dino_model", type=str, default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--panel_cell_inches", type=float, default=4.2)
    parser.add_argument("--panel_dpi", type=int, default=220)
    parser.add_argument("--input_display_height", type=int, default=900)
    parser.add_argument("--panel_display_height", type=int, default=1400)
    parser.add_argument("--gpu_retry", type=int, default=8)
    parser.add_argument("--gpu_retry_sleep_sec", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layers.check_gpu_or_exit(retry=int(args.gpu_retry), retry_sleep_sec=float(args.gpu_retry_sleep_sec))

    output_dir = Path(args.output_dir)
    viz_dir = output_dir / "viz_stream"
    viz_dir.mkdir(parents=True, exist_ok=True)

    acdc_root = Path(args.acdc_root)
    rgb_base = layers.find_rgb_base(acdc_root)
    browse_root = Path(args.browse_root) if args.browse_root else (rgb_base / args.condition)
    if not browse_root.exists():
        print(f"[Error] Browse directory not found: {browse_root}", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    segformer = SegFormerBackbone(model_name=args.segformer_model, num_classes=19).to(device).eval()
    teacher = DinoTeacher(model_name=args.dino_model).to(device).eval()
    amp_enabled = bool(args.amp)

    app_state = {
        "current_path": "",
        "image_uint8": None,
        "stage_feats": None,
        "layer_feats": None,
        "layer_ids": None,
        "click_count": 0,
        "anchors_px": [],
        "anchors_grid": [],
    }

    def load_selected(path_val: str, state: dict):
        if not path_val:
            return gr.update(), gr.update(), "Select an image file.", state
        image_path = Path(path_val)
        if image_path.is_dir():
            return gr.update(), gr.update(), f"Selected folder: {image_path}. Double-click an image file to open it.", state
        if not image_path.exists():
            return gr.update(), gr.update(), f"File not found: {image_path}", state
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            return gr.update(), gr.update(), f"Unsupported image format: {image_path.name}", state

        image_tensor, image_uint8 = layers.load_preprocessed_image(
            image_path,
            resize_short=int(args.resize_short),
            square_crop_size=int(args.square_crop_size),
            pad_multiple=int(args.pad_multiple),
        )
        layer_ids, stage_features, layer_features = layers.extract_image_features(
            image_tensor, segformer, teacher, device, amp_enabled
        )

        state = {
            "current_path": str(image_path),
            "image_uint8": image_uint8,
            "stage_feats": stage_features,
            "layer_feats": layer_features,
            "layer_ids": layer_ids,
            "click_count": 0,
            "anchors_px": [],
            "anchors_grid": [],
        }
        Image.fromarray(image_uint8).save(viz_dir / "latest_input_anchors.png")
        status = f"loaded: {image_path.name}\nsize={image_uint8.shape[1]}x{image_uint8.shape[0]}\nClick the input image to place an anchor."
        return image_uint8, None, status, state

    def click_on_input(img_val, state: dict, evt: gr.SelectData):
        if state is None or not state.get("current_path"):
            return gr.update(), gr.update(), "Select an image file first.", state
        if state.get("image_uint8") is None:
            return gr.update(), gr.update(), "No image loaded.", state

        x = y = None
        click_coords = getattr(evt, "index", None)
        if isinstance(click_coords, (tuple, list)) and len(click_coords) >= 2:
            x = float(click_coords[0])
            y = float(click_coords[1])
        if x is None or y is None:
            return gr.update(), gr.update(), "Could not read the click coordinates.", state

        image_uint8 = state["image_uint8"]
        h, w = image_uint8.shape[:2]
        px = int(np.clip(round(x), 0, w - 1))
        py = int(np.clip(round(y), 0, h - 1))
        gy, gx = layers.pixel_to_grid(px=px, py=py, w=w, h=h, grid=int(args.viz_grid_size))

        state["click_count"] += 1
        click_idx = int(state["click_count"])
        state["anchors_px"].append((px, py))
        state["anchors_grid"].append((gy, gx))

        labels = [f"A{anchor_idx+1} ({grid_point[0]},{grid_point[1]})" for anchor_idx, grid_point in enumerate(state["anchors_grid"])]
        overlay = layers.draw_anchor_overlay(image_uint8, state["anchors_px"], labels)
        Image.fromarray(overlay).save(viz_dir / "latest_input_anchors.png")
        Image.fromarray(overlay).save(viz_dir / f"input_click_{click_idx:04d}.png")

        panel = layers.render_panel_4x7(
            stage_feats_one=state["stage_feats"],
            layer_feats_one=state["layer_feats"],
            layer_ids=state["layer_ids"],
            viz_grid_size=int(args.viz_grid_size),
            anchor_gy_gx=(gy, gx),
            image_name=Path(state["current_path"]).name,
            click_idx=click_idx,
            panel_cell_inches=float(args.panel_cell_inches),
            panel_dpi=int(args.panel_dpi),
        )
        panel_name = f"panel_click_{click_idx:04d}_g{gy:02d}_{gx:02d}.png"
        Image.fromarray(panel).save(viz_dir / panel_name)
        Image.fromarray(panel).save(viz_dir / "latest_panel.png")

        status = (
            f"click={click_idx}, pixel=({px},{py}), grid=({gy},{gx})\n"
            f"panel={viz_dir / panel_name}"
        )
        return overlay, panel, status, state

    with gr.Blocks(title="DINO-SegFormer Anchor Picker (Gradio)", css=APP_CSS) as demo:
        gr.Markdown(
            "## DINO-SegFormer Anchor Picker (Gradio)\n"
            "- On the left, browse for an image and click it to place an anchor.\n"
            "- The 4x7 panel on the right shows token similarity for that anchor.\n"
        )
        with gr.Row(elem_id="main_row"):
            with gr.Column(scale=1, min_width=460, elem_id="left_col"):
                file_explorer = gr.FileExplorer(
                    root_dir=str(browse_root),
                    glob="**/*",
                    file_count="single",
                    label=f"Browse Root: {browse_root}",
                    elem_id="file_picker",
                )
                input_image = gr.Image(
                    type="numpy",
                    label="Input + red anchors",
                    interactive=True,
                    height=int(args.input_display_height),
                    elem_id="input_img",
                )
                status_box = gr.Textbox(label="Status", lines=5)
            with gr.Column(scale=3, min_width=980, elem_id="right_col"):
                panel_image = gr.Image(
                    type="numpy",
                    label="4x7 panel",
                    height=int(args.panel_display_height),
                    elem_id="panel_img",
                )
        state_component = gr.State(app_state)

        file_explorer.change(
            fn=load_selected,
            inputs=[file_explorer, state_component],
            outputs=[input_image, panel_image, status_box, state_component],
        )
        input_image.select(
            fn=click_on_input,
            inputs=[input_image, state_component],
            outputs=[input_image, panel_image, status_box, state_component],
        )

    print(f"[gradio] output_dir={output_dir}")
    print(f"[gradio] browse_root={browse_root}")
    print(f"[gradio] URL=http://{args.host}:{args.port}")
    demo.queue().launch(server_name=args.host, server_port=args.port, inbrowser=False, share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
