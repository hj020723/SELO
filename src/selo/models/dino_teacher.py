"""Frozen DINOv3 teacher (patch tokens only)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel


class DinoTeacher(nn.Module):
    def __init__(self, model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"):
        super().__init__()
        self.dino = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.dino.requires_grad_(False)
        self.eval()

        config = self.dino.config
        self.patch_size = getattr(config, "patch_size", 16)
        self.embed_dim = getattr(config, "hidden_size", 1024)
        self.num_layers = getattr(config, "num_hidden_layers", 24)
        num_register_tokens = getattr(config, "num_register_tokens", 0)
        self.num_prefix_tokens = 1 + num_register_tokens

    def train(self, mode: bool = True):
        return super().train(False)

    def _align_to_patch(self, x: torch.Tensor, mode: str = "resize"):
        _, _, height, width = x.shape
        if mode == "resize":
            aligned_height = max((height // self.patch_size) * self.patch_size, self.patch_size)
            aligned_width = max((width // self.patch_size) * self.patch_size, self.patch_size)
            if aligned_height != height or aligned_width != width:
                x = F.interpolate(
                    x, size=(aligned_height, aligned_width), mode="bilinear", align_corners=False
                )
            return x, aligned_height, aligned_width
        if mode == "pad":
            aligned_height = int(math.ceil(height / self.patch_size) * self.patch_size)
            aligned_width = int(math.ceil(width / self.patch_size) * self.patch_size)
            if aligned_height != height or aligned_width != width:
                pad_bottom = aligned_height - height
                pad_right = aligned_width - width
                x = F.pad(x, (0, pad_right, 0, pad_bottom), mode="constant", value=0.0)
            return x, aligned_height, aligned_width
        raise ValueError(f"align mode must be resize or pad, got {mode}")

    @torch.no_grad()
    def get_patch_tokens(self, x: torch.Tensor, align_mode: str = "resize"):
        x, aligned_height, aligned_width = self._align_to_patch(x, align_mode)
        grid_height, grid_width = aligned_height // self.patch_size, aligned_width // self.patch_size
        outputs = self.dino(pixel_values=x, output_hidden_states=False, return_dict=True)
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        sequence_length = hidden_states.shape[1]
        patch_count = grid_height * grid_width
        prefix_count = sequence_length - patch_count

        if prefix_count < 0:
            raise RuntimeError(
                f"[DinoTeacher] seq_len smaller than expected patches: "
                f"seq_len={sequence_length}, expected={patch_count}, (h,w)=({grid_height},{grid_width}), patch_size={self.patch_size}"
            )

        if prefix_count != self.num_prefix_tokens:
            raise RuntimeError(
                f"[DinoTeacher] prefix token mismatch: "
                f"seq_len={sequence_length}, expected={patch_count}, prefix={prefix_count}, "
                f"cfg_num_prefix_tokens={self.num_prefix_tokens}, (h,w)=({grid_height},{grid_width})"
            )

        tokens = hidden_states[:, prefix_count:, :]  # [B, h*w, D]
        return tokens, (grid_height, grid_width)
