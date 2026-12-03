"""SELO v0 model: stage3 tiny adapter + projector + frozen DINO teacher."""

from __future__ import annotations

import torch
from torch import nn

from .dino_teacher import DinoTeacher
from .segformer_backbone import SegFormerBackbone


class LayerNorm2d(nn.Module):
    """LayerNorm over channel dim for NCHW tensors."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(int(channels), eps=float(eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, H, W, C] for nn.LayerNorm(C)
        channels_last = x.permute(0, 2, 3, 1)
        channels_last = self.ln(channels_last)
        return channels_last.permute(0, 3, 1, 2).contiguous()


class Projector2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        proj_type: str = "conv",
        mlp_hidden: int = 256,
        ln_eps: float = 1e-6,
    ):
        super().__init__()
        proj_type = str(proj_type).lower().strip()
        self.proj_type = proj_type

        if proj_type in ("conv", "linear", "1x1"):
            self.proj = nn.Conv2d(int(in_channels), int(out_channels), kernel_size=1, bias=True)
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.proj.bias)
            return

        if proj_type in ("mlp", "mlp2", "mlp2ln"):
            hidden_channels = int(mlp_hidden)
            if hidden_channels <= 0:
                raise ValueError(f"mlp_hidden must be > 0 (got {mlp_hidden})")
            self.proj = nn.Sequential(
                nn.Conv2d(int(in_channels), hidden_channels, kernel_size=1, bias=True),
                nn.GELU(),
                LayerNorm2d(hidden_channels, eps=float(ln_eps)),
                nn.Conv2d(hidden_channels, int(out_channels), kernel_size=1, bias=True),
            )
            nn.init.normal_(self.proj[0].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.proj[0].bias)
            nn.init.normal_(self.proj[3].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.proj[3].bias)
            return

        raise ValueError(f"Unknown proj_type: {proj_type}. Use 'conv' or 'mlp'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TinyResidualAdapter2d(nn.Module):
    def __init__(self, channels: int, hidden_ratio: float = 1, scale_init: float = 0.1):
        super().__init__()
        hidden_channels = max(1, int(channels * hidden_ratio))
        self.conv1 = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.dwconv = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            bias=False,
        )
        self.conv2 = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((int(channels),), float(scale_init)))

        # A zero output projection makes the adapter an identity at initialization.
        nn.init.dirac_(self.dwconv.weight)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.act(self.conv1(x))
        residual = self.dwconv(residual)
        residual = self.conv2(residual)
        return x + self.scale.view(1, -1, 1, 1) * residual


class SeloV0Model(nn.Module):
    def __init__(
        self,
        segformer_model: str = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        dino_model: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        num_classes: int = 19,
        adapter_hidden_ratio: float = 0.25,
        adapter_scale: float = 0.1,
        proj_type: str = "conv",
        proj_mlp_hidden: int = 256,
    ):
        super().__init__()
        self.backbone = SegFormerBackbone(model_name=segformer_model, num_classes=num_classes)
        stage3_channels = self.backbone.out_channels[2]
        self.stage3_adapter = TinyResidualAdapter2d(
            channels=stage3_channels,
            hidden_ratio=adapter_hidden_ratio,
            scale_init=adapter_scale,
        )
        self.dino_teacher = DinoTeacher(model_name=dino_model)
        teacher_channels = self.dino_teacher.embed_dim
        self.stage3_proj = Projector2d(
            stage3_channels,
            teacher_channels,
            proj_type=proj_type,
            mlp_hidden=int(proj_mlp_hidden),
        )

    def freeze_backbone(self):
        self.backbone.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
        use_dino: bool = True,
        compute_logits: bool = True,
    ) -> dict:
        f1, f2, raw_stage3 = self.backbone.forward_stage3(x)
        adapted_stage3 = self.stage3_adapter(raw_stage3)

        outputs = {
            "logits": None,
            "features": {"f1": f1, "f2": f2, "f3": adapted_stage3},
            "stage3_raw": raw_stage3,
            "stage3_adapt": adapted_stage3,
        }

        if compute_logits:
            f4 = self.backbone.forward_from_stage3(adapted_stage3)
            logits = self.backbone.forward_decoder([f1, f2, adapted_stage3, f4])
            outputs["logits"] = logits
            outputs["features"].update({"f4": f4})

        if use_dino:
            with torch.no_grad():
                tokens, (grid_height, grid_width) = self.dino_teacher.get_patch_tokens(x, align_mode="resize")
            batch_size, _patch_count, embedding_dim = tokens.shape
            teacher_features = tokens.permute(0, 2, 1).reshape(
                batch_size, embedding_dim, grid_height, grid_width
            )
            outputs["dino_feat"] = teacher_features
            outputs["dino_grid"] = (grid_height, grid_width)

        return outputs
