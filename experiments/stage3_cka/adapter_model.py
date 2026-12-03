"""Stage3 adapter model for SFDA CKA training."""

from __future__ import annotations

import torch
from torch import nn

from selo.models.dino_teacher import DinoTeacher
from selo.models.segformer_backbone import SegFormerBackbone


class BottleneckDWResidualAdapter(nn.Module):
    """Bottleneck + depthwise conv adapter producing delta feature."""

    def __init__(self, in_channels: int = 320, bottleneck: int = 128):
        super().__init__()
        self.reduce = nn.Conv2d(int(in_channels), int(bottleneck), kernel_size=1, bias=True)
        self.dwconv = nn.Conv2d(
            int(bottleneck),
            int(bottleneck),
            kernel_size=3,
            padding=1,
            groups=int(bottleneck),
            bias=True,
        )
        self.act = nn.GELU()
        self.expand = nn.Conv2d(int(bottleneck), int(in_channels), kernel_size=1, bias=True)

        # Stable start: near-zero residual update.
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.reduce(x)
        hidden = self.dwconv(hidden)
        hidden = self.act(hidden)
        hidden = self.expand(hidden)
        return hidden


class SpatialGate(nn.Module):
    """Spatial gate g in shape [B,1,H,W]."""

    def __init__(self, in_channels: int = 320, bias_init: float = -4.0):
        super().__init__()
        channels = int(in_channels)
        self.dwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=True,
        )
        norm_groups = min(32, channels)
        while channels % norm_groups != 0 and norm_groups > 1:
            norm_groups //= 2
        self.norm = nn.GroupNorm(num_groups=norm_groups, num_channels=channels, eps=1e-5, affine=True)
        self.proj = nn.Conv2d(channels, 1, kernel_size=1, bias=True)

        # Keep gate nearly closed, but preserve gradient path for DWConv.
        with torch.no_grad():
            self.dwconv.weight.zero_()
            self.dwconv.weight[:, 0, 1, 1] = 1.0  # identity-like depthwise kernel
            if self.dwconv.bias is not None:
                self.dwconv.bias.zero_()
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.proj.bias, float(bias_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.dwconv(x)
        hidden = self.norm(hidden)
        hidden = self.proj(hidden)
        return torch.sigmoid(hidden)


class Stage3CKAModel(nn.Module):
    """SegFormer backbone + stage3 adapter + optional frozen DINO teacher."""

    def __init__(
        self,
        *,
        segformer_model: str = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        dino_model: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        dino_layer: int = 24,
        num_classes: int = 19,
        adapter_bottleneck: int = 128,
        gate_bias_init: float = -4.0,
        enable_dino: bool = True,
        force_gate_one: bool = False,
    ):
        super().__init__()
        self.backbone = SegFormerBackbone(model_name=segformer_model, num_classes=num_classes)
        stage3_channels = int(self.backbone.out_channels[2])
        self.stage3_adapter = BottleneckDWResidualAdapter(
            in_channels=stage3_channels,
            bottleneck=int(adapter_bottleneck),
        )
        self.stage3_gate = SpatialGate(in_channels=stage3_channels, bias_init=float(gate_bias_init))
        self.force_gate_one = bool(force_gate_one)

        self.enable_dino = bool(enable_dino)
        self.dino_layer = int(dino_layer)
        self.dino_teacher: DinoTeacher | None = None
        if self.enable_dino:
            self.dino_teacher = DinoTeacher(model_name=dino_model)

    def freeze_backbone(self) -> None:
        self.backbone.requires_grad_(False)

    def freeze_dino(self) -> None:
        if self.dino_teacher is not None:
            self.dino_teacher.requires_grad_(False).eval()

    @torch.no_grad()
    def _extract_dino_layer_features(
        self,
        x: torch.Tensor,
        *,
        strict_same_resolution: bool = True,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        if self.dino_teacher is None:
            raise RuntimeError("DINO teacher is disabled (enable_dino=False).")

        teacher = self.dino_teacher
        aligned_input, aligned_height, aligned_width = teacher._align_to_patch(x, mode="resize")
        if strict_same_resolution and (aligned_height != x.shape[-2] or aligned_width != x.shape[-1]):
            raise RuntimeError(
                "DINO alignment changed input resolution. "
                f"input={tuple(x.shape[-2:])}, aligned={(aligned_height, aligned_width)}"
            )

        grid_height, grid_width = aligned_height // teacher.patch_size, aligned_width // teacher.patch_size
        expected_patches = grid_height * grid_width
        teacher_output = teacher.dino(pixel_values=aligned_input, output_hidden_states=True, return_dict=True)
        hidden_states = teacher_output.hidden_states
        if self.dino_layer <= 0 or self.dino_layer >= len(hidden_states):
            raise RuntimeError(
                f"Invalid dino_layer={self.dino_layer}. "
                f"valid layer index range is [1, {len(hidden_states)-1}]"
            )

        # For the final transformer block, use post-LN tokens (`last_hidden_state`).
        # Earlier layers keep pre-LN hidden states for layer-wise probing consistency.
        if self.dino_layer == (len(hidden_states) - 1):
            layer_tokens = teacher_output.last_hidden_state  # [B, seq, D]
        else:
            layer_tokens = hidden_states[self.dino_layer]  # [B, seq, D]
        sequence_length = int(layer_tokens.shape[1])
        prefix_count = sequence_length - int(expected_patches)
        if prefix_count < 0:
            raise RuntimeError(f"DINO token mismatch: seq_len={sequence_length}, expected={expected_patches}")
        if prefix_count != teacher.num_prefix_tokens:
            raise RuntimeError(
                "DINO prefix token mismatch: "
                f"seq_len={sequence_length}, expected={expected_patches}, prefix={prefix_count}, "
                f"cfg_prefix={teacher.num_prefix_tokens}"
            )
        tokens = layer_tokens[:, prefix_count:, :]  # [B, ph*pw, D]
        feature_map = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], grid_height, grid_width)
        return feature_map, (grid_height, grid_width)

    def forward(
        self,
        x: torch.Tensor,
        *,
        adapter_enabled: bool = True,
        return_intermediates: bool = False,
        gate_detach_for_align: bool = True,
        update_mask: torch.Tensor | None = None,
        use_dino: bool = False,
        compute_logits: bool = True,
        need_stage4_anchor: bool = False,
        strict_dino_resolution: bool = True,
    ) -> dict:
        stage1_features, stage2_features, stage3_raw = self.backbone.forward_stage3(x)
        mask_shape = (stage3_raw.shape[0], 1, *stage3_raw.shape[-2:])
        if adapter_enabled:
            delta = self.stage3_adapter(stage3_raw)
            if self.force_gate_one:
                gate = stage3_raw.new_ones(mask_shape)
            else:
                gate = self.stage3_gate(stage3_raw)
            if update_mask is None:
                spatial_mask = stage3_raw.new_ones(mask_shape)
            else:
                spatial_mask = update_mask
                if spatial_mask.dim() == 3:
                    spatial_mask = spatial_mask.unsqueeze(1)
                if spatial_mask.shape[-2:] != stage3_raw.shape[-2:]:
                    spatial_mask = torch.nn.functional.interpolate(
                        spatial_mask.float(),
                        size=stage3_raw.shape[-2:],
                        mode="nearest",
                    )
                spatial_mask = spatial_mask.to(device=stage3_raw.device, dtype=stage3_raw.dtype).clamp(0.0, 1.0)
            update = spatial_mask * gate * delta
            alignment_gate = gate.detach() if bool(gate_detach_for_align) else gate
            stage3_aligned = stage3_raw + spatial_mask * alignment_gate * delta
            stage3_adapted = stage3_raw + update
        else:
            stage3_adapted = stage3_raw
            if return_intermediates:
                delta = torch.zeros_like(stage3_raw)
                gate = stage3_raw.new_zeros(mask_shape)
                update = torch.zeros_like(stage3_raw)
                spatial_mask = stage3_raw.new_zeros(mask_shape)
                alignment_gate = gate
                stage3_aligned = stage3_raw

        output = {"logits": None}
        if return_intermediates or adapter_enabled:
            output.update(
                {
                    "stage3_raw": stage3_raw,
                    "delta": delta,
                    "gate": gate,
                    "gate_align": alignment_gate,
                    "update_mask": spatial_mask,
                    "update": update,
                    "stage3_adapt": stage3_adapted,
                    "stage3_align": stage3_aligned,
                    "stage4_adapt": None,
                    "stage4_base": None,
                }
            )

        if compute_logits or need_stage4_anchor:
            stage4_adapted = self.backbone.forward_from_stage3(stage3_adapted)
            if return_intermediates or adapter_enabled:
                output["stage4_adapt"] = stage4_adapted
            if compute_logits:
                logits = self.backbone.forward_decoder([stage1_features, stage2_features, stage3_adapted, stage4_adapted])
                output["logits"] = logits

        if need_stage4_anchor and (return_intermediates or adapter_enabled):
            with torch.no_grad():
                stage4_baseline = self.backbone.forward_from_stage3(stage3_raw)
            output["stage4_base"] = stage4_baseline

        if use_dino:
            if not self.enable_dino:
                raise RuntimeError("use_dino=True but model was initialized with enable_dino=False.")
            with torch.no_grad():
                dino_features, dino_grid = self._extract_dino_layer_features(
                    x,
                    strict_same_resolution=bool(strict_dino_resolution),
                )
            output["dino_feat"] = dino_features
            output["dino_grid"] = dino_grid

        return output
