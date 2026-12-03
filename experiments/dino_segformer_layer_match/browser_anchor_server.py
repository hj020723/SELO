#!/usr/bin/env python3
"""Browser-based anchor picker with 4x7 token similarity panel."""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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


def image_to_data_url(img_uint8: np.ndarray) -> str:
    image_buffer = io.BytesIO()
    Image.fromarray(img_uint8).save(image_buffer, format="PNG")
    encoded_image = base64.b64encode(image_buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded_image}"


class BrowserState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.output_dir = Path(args.output_dir)
        self.viz_dir = self.output_dir / "viz_stream"
        self.viz_dir.mkdir(parents=True, exist_ok=True)

        self.items = layers.collect_acdc_images(Path(args.acdc_root), [args.condition], bool(args.include_ref))
        if len(self.items) == 0:
            raise RuntimeError("No images found for selected condition/split.")

        self.device = torch.device("cuda")
        self.segformer = SegFormerBackbone(model_name=args.segformer_model, num_classes=19).to(self.device).eval()
        self.teacher = DinoTeacher(model_name=args.dino_model).to(self.device).eval()

        self.amp_enabled = bool(args.amp)

        self.current_idx = -1
        self.current_item: layers.ImageItem | None = None
        self.current_image_uint8: np.ndarray | None = None
        self.current_stage_feats: list[torch.Tensor] = []
        self.current_layer_feats: list[torch.Tensor] = []
        self.layer_ids: list[int] = []
        self.click_count = 0
        self.anchors_px: list[tuple[int, int]] = []
        self.anchors_grid: list[tuple[int, int]] = []

        idx = int(np.clip(args.image_index, 0, len(self.items) - 1))
        self.select_index(idx)

    def list_payload(self) -> dict:
        files = []
        for image_idx, item in enumerate(self.items):
            files.append(
                {
                    "idx": image_idx,
                    "name": item.path.name,
                    "path": str(item.path),
                    "split": item.split_dir,
                    "is_ref": int(item.is_ref),
                }
            )
        return {
            "total": len(self.items),
            "current_idx": self.current_idx,
            "files": files,
        }

    def _save_anchor_overlay(self, overlay: np.ndarray) -> None:
        Image.fromarray(overlay).save(self.viz_dir / "latest_input_anchors.png")
        Image.fromarray(overlay).save(self.viz_dir / f"input_click_{self.click_count:04d}.png")

    def select_index(self, idx: int) -> dict:
        with self.lock:
            idx = int(np.clip(idx, 0, len(self.items) - 1))
            item = self.items[idx]
            image_tensor, image_uint8 = layers.load_preprocessed_image(
                item.path,
                resize_short=int(self.args.resize_short),
                square_crop_size=int(self.args.square_crop_size),
                pad_multiple=int(self.args.pad_multiple),
            )
            layer_ids, stage_feats_one, layer_feats_one = layers.extract_image_features(
                image_tensor, self.segformer, self.teacher, self.device, self.amp_enabled
            )

            self.current_idx = idx
            self.current_item = item
            self.current_image_uint8 = image_uint8
            self.layer_ids = layer_ids
            self.current_stage_feats = stage_feats_one
            self.current_layer_feats = layer_feats_one
            self.click_count = 0
            self.anchors_px = []
            self.anchors_grid = []

            Image.fromarray(image_uint8).save(self.viz_dir / "latest_input_anchors.png")
            Image.fromarray(image_uint8).save(self.viz_dir / f"input_idx_{idx:05d}.png")

            return {
                "ok": True,
                "idx": self.current_idx,
                "total": len(self.items),
                "image_path": str(item.path),
                "image_name": item.path.name,
                "image_data_url": image_to_data_url(image_uint8),
                "overlay_data_url": image_to_data_url(image_uint8),
                "panel_data_url": "",
                "message": f"selected idx={idx} ({item.path.name})",
            }

    def click_anchor(self, px: float, py: float) -> dict:
        with self.lock:
            if self.current_image_uint8 is None or self.current_item is None:
                return {"ok": False, "message": "no image selected"}

            h, w = self.current_image_uint8.shape[:2]
            pixel_x = int(np.clip(round(float(px)), 0, w - 1))
            pixel_y = int(np.clip(round(float(py)), 0, h - 1))
            gy, gx = layers.pixel_to_grid(px=pixel_x, py=pixel_y, w=w, h=h, grid=int(self.args.viz_grid_size))

            self.click_count += 1
            self.anchors_px.append((pixel_x, pixel_y))
            self.anchors_grid.append((gy, gx))
            labels = [f"A{anchor_idx+1} ({grid_point[0]},{grid_point[1]})" for anchor_idx, grid_point in enumerate(self.anchors_grid)]

            overlay = layers.draw_anchor_overlay(self.current_image_uint8, self.anchors_px, labels)
            self._save_anchor_overlay(overlay)

            panel = layers.render_panel_4x7(
                stage_feats_one=self.current_stage_feats,
                layer_feats_one=self.current_layer_feats,
                layer_ids=self.layer_ids,
                viz_grid_size=int(self.args.viz_grid_size),
                anchor_gy_gx=(gy, gx),
                image_name=self.current_item.path.name,
                click_idx=self.click_count,
            )
            panel_name = f"panel_click_{self.click_count:04d}_idx{self.current_idx:05d}_g{gy:02d}_{gx:02d}.png"
            Image.fromarray(panel).save(self.viz_dir / panel_name)
            Image.fromarray(panel).save(self.viz_dir / "latest_panel.png")

            return {
                "ok": True,
                "idx": self.current_idx,
                "click_count": self.click_count,
                "pixel": [pixel_x, pixel_y],
                "grid": [gy, gx],
                "image_name": self.current_item.path.name,
                "overlay_data_url": image_to_data_url(overlay),
                "panel_data_url": image_to_data_url(panel),
                "panel_file": str(self.viz_dir / panel_name),
                "message": f"click={self.click_count}, pixel=({pixel_x},{pixel_y}), grid=({gy},{gx})",
            }


HTML_PAGE = r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>DINO-SegFormer Anchor Browser</title>
  <style>
    :root { --bg:#f4f7fb; --panel:#ffffff; --line:#dbe3ef; --ink:#1b2638; --muted:#4f6078; --accent:#0057b8; }
    html, body { margin:0; padding:0; background:var(--bg); color:var(--ink); font-family: "Iosevka Aile", "IBM Plex Sans KR", sans-serif; }
    .root { display:flex; height:100vh; gap:12px; padding:12px; box-sizing:border-box; }
    .left { width:32%; min-width:320px; background:var(--panel); border:1px solid var(--line); border-radius:10px; display:flex; flex-direction:column; }
    .right { flex:1; background:var(--panel); border:1px solid var(--line); border-radius:10px; display:flex; flex-direction:column; }
    .head { padding:10px 12px; border-bottom:1px solid var(--line); display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
    .head b { color:var(--accent); }
    .meta { font-size:12px; color:var(--muted); margin-left:auto; }
    .files { overflow:auto; padding:6px; }
    .file { padding:8px; border:1px solid transparent; border-radius:8px; cursor:default; user-select:none; }
    .file:hover { border-color:var(--line); background:#f8fbff; }
    .file.sel { border-color:var(--accent); background:#edf4ff; }
    .file .idx { color:var(--accent); font-weight:700; margin-right:8px; }
    .file .name { font-weight:600; }
    .file .path { font-size:12px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .viewer { display:grid; grid-template-columns: 1fr 1fr; gap:10px; padding:10px; overflow:auto; }
    .box { border:1px solid var(--line); border-radius:8px; padding:8px; background:#fff; }
    .box h4 { margin:0 0 8px 0; font-size:13px; color:var(--accent); }
    .box img { width:100%; height:auto; border:1px solid var(--line); border-radius:6px; }
    .status { padding:8px 12px; border-top:1px solid var(--line); font-size:13px; color:var(--muted); white-space:pre-wrap; }
    button, input { border:1px solid var(--line); background:#fff; border-radius:8px; padding:6px 10px; font-size:13px; }
    button:hover { border-color:var(--accent); }
    @media (max-width: 1000px) { .root { flex-direction:column; height:auto; } .left { width:100%; min-width:0; } .viewer { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="root">
    <section class="left">
      <div class="head">
        <b>Input Folder Sweep</b>
        <button id="prevBtn">Prev</button>
        <button id="nextBtn">Next</button>
        <input id="jumpIdx" type="number" min="0" value="0" style="width:80px"/>
        <button id="jumpBtn">Go</button>
        <span class="meta" id="metaText">loading...</span>
      </div>
      <div class="files" id="fileList"></div>
    </section>
    <section class="right">
      <div class="head">
        <b>Double-click file to open</b>
        <span class="meta">Click the input image to update the 4x7 panel.</span>
      </div>
      <div class="viewer">
        <div class="box">
          <h4>Input + Anchors (red dots)</h4>
          <img id="inputImage" alt="input"/>
        </div>
        <div class="box">
          <h4>4x7 Panel (Seg 4 + DINO 24)</h4>
          <img id="panelImage" alt="panel"/>
        </div>
      </div>
      <div class="status" id="statusText">ready</div>
    </section>
  </div>
<script>
  let files = [];
  let currentIdx = 0;
  const fileListEl = document.getElementById("fileList");
  const inputImg = document.getElementById("inputImage");
  const panelImg = document.getElementById("panelImage");
  const statusEl = document.getElementById("statusText");
  const metaEl = document.getElementById("metaText");

  function setStatus(msg) { statusEl.textContent = msg || ""; }
  function setMeta() { metaEl.textContent = `idx=${currentIdx} / total=${files.length}`; }

  function renderFileList() {
    fileListEl.innerHTML = "";
    files.forEach((f) => {
      const div = document.createElement("div");
      div.className = "file" + (f.idx === currentIdx ? " sel" : "");
      div.dataset.idx = String(f.idx);
      div.innerHTML = `<div><span class="idx">#${f.idx}</span><span class="name">${f.name}</span></div><div class="path">${f.path}</div>`;
      div.ondblclick = () => selectIndex(f.idx);
      div.onclick = () => {
        document.getElementById("jumpIdx").value = String(f.idx);
      };
      fileListEl.appendChild(div);
    });
  }

  async function apiGet(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`GET ${url} failed: ${r.status}`);
    return r.json();
  }

  async function apiPost(url, payload) {
    const r = await fetch(url, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload) });
    if (!r.ok) throw new Error(`POST ${url} failed: ${r.status}`);
    return r.json();
  }

  async function loadList() {
    const d = await apiGet("/api/list");
    files = d.files || [];
    currentIdx = d.current_idx || 0;
    renderFileList();
    setMeta();
  }

  async function selectIndex(idx) {
    const d = await apiGet(`/api/select?idx=${idx}`);
    if (!d.ok) throw new Error(d.message || "select failed");
    currentIdx = d.idx;
    inputImg.src = d.overlay_data_url || d.image_data_url;
    panelImg.src = "";
    document.getElementById("jumpIdx").value = String(currentIdx);
    renderFileList();
    setMeta();
    setStatus(d.message + "\n" + d.image_path);
  }

  async function clickAnchor(ev) {
    if (!inputImg.src) return;
    const rect = inputImg.getBoundingClientRect();
    const xDisp = ev.clientX - rect.left;
    const yDisp = ev.clientY - rect.top;
    const x = xDisp * (inputImg.naturalWidth / rect.width);
    const y = yDisp * (inputImg.naturalHeight / rect.height);
    const d = await apiPost("/api/click", {x, y});
    if (!d.ok) throw new Error(d.message || "click failed");
    inputImg.src = d.overlay_data_url;
    panelImg.src = d.panel_data_url;
    setStatus(d.message + "\n" + d.panel_file);
  }

  document.getElementById("prevBtn").onclick = () => selectIndex(Math.max(0, currentIdx - 1));
  document.getElementById("nextBtn").onclick = () => selectIndex(Math.min(files.length - 1, currentIdx + 1));
  document.getElementById("jumpBtn").onclick = () => {
    const v = Number(document.getElementById("jumpIdx").value || "0");
    if (!Number.isFinite(v)) return;
    selectIndex(Math.max(0, Math.min(files.length - 1, Math.floor(v))));
  };
  inputImg.onclick = (ev) => clickAnchor(ev).catch((e) => setStatus(String(e)));

  (async () => {
    try {
      await loadList();
      await selectIndex(currentIdx);
      setStatus("Ready. Double-click a file to open it, or click the input image to place an anchor.");
    } catch (e) {
      setStatus(String(e));
    }
  })();
</script>
</body>
</html>
"""


class AnchorHandler(BaseHTTPRequestHandler):
    state: BrowserState | None = None

    def _send_json(self, code: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, code: int, html: str):
        body = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            self._send_html(200, HTML_PAGE)
            return
        if self.state is None:
            self._send_json(500, {"ok": False, "message": "server state not initialized"})
            return
        if path == "/api/health":
            self._send_json(200, {"ok": True})
            return
        if path == "/api/list":
            payload = self.state.list_payload()
            payload["ok"] = True
            self._send_json(200, payload)
            return
        if path == "/api/select":
            query_params = parse_qs(parsed.query)
            try:
                image_idx = int(query_params.get("idx", [self.state.current_idx])[0])
                data = self.state.select_index(image_idx)
                self._send_json(200, data)
            except (OSError, RuntimeError, ValueError, TypeError, LookupError, OverflowError) as exc:
                self._send_json(500, {"ok": False, "message": str(exc)})
            return
        self._send_json(404, {"ok": False, "message": f"not found: {path}"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if self.state is None:
            self._send_json(500, {"ok": False, "message": "server state not initialized"})
            return
        if parsed.path != "/api/click":
            self._send_json(404, {"ok": False, "message": f"not found: {parsed.path}"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            request_body = self.rfile.read(content_length)
            payload = json.loads(request_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("Expected a JSON object with x and y coordinates.")
            x = float(payload.get("x", 0.0))
            y = float(payload.get("y", 0.0))
            data = self.state.click_anchor(x, y)
            self._send_json(200, data)
        except (OSError, RuntimeError, ValueError, TypeError, LookupError, OverflowError) as exc:
            self._send_json(500, {"ok": False, "message": str(exc)})

    def log_message(self, fmt: str, *args):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"{timestamp} | {self.address_string()} | {fmt % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Browser anchor picker server")
    parser.add_argument("--acdc_root", type=str, default="/mnt/d/ACDC")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "runs" / "dino_segformer_layer_match" / "browser_picker"),
    )
    parser.add_argument("--condition", type=str, default="night", choices=layers.CONDITIONS)
    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument("--include_ref", dest="include_ref", action="store_true")
    reference_group.add_argument("--exclude_ref", dest="include_ref", action="store_false")
    parser.set_defaults(include_ref=False)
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
    parser.add_argument("--gpu_retry", type=int, default=8)
    parser.add_argument("--gpu_retry_sleep_sec", type=float, default=2.0)
    parser.add_argument("--dry_run", action="store_true", help="load first image, one center click, then exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layers.check_gpu_or_exit(retry=int(args.gpu_retry), retry_sleep_sec=float(args.gpu_retry_sleep_sec))

    state = BrowserState(args)
    print(f"[server] condition={args.condition}, include_ref={args.include_ref}, images={len(state.items)}")
    print(f"[server] output_dir={state.output_dir}")
    print(f"[server] selected={state.current_item.path if state.current_item else '-'}")

    if args.dry_run:
        assert state.current_image_uint8 is not None
        h, w = state.current_image_uint8.shape[:2]
        state.click_anchor(w * 0.5, h * 0.5)
        print("[server] dry_run done: generated latest_input_anchors.png + latest_panel.png")
        return 0

    AnchorHandler.state = state
    server = ThreadingHTTPServer((args.host, args.port), AnchorHandler)
    print(f"[server] URL: http://{args.host}:{args.port}")
    print("[server] In the browser, double-click a file to select an image, then click the image to place an anchor.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())