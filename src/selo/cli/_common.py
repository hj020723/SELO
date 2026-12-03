"""Shared setup for SELO commands."""

import torch

from selo.models import SeloV0Model


def add_model_arguments(parser, *, hidden_ratio=0.25, scale=0.1):
    parser.add_argument("--segformer_model", default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    parser.add_argument("--dino_model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--num_classes", type=int, default=19)
    parser.add_argument("--adapter_hidden_ratio", type=float, default=hidden_ratio)
    parser.add_argument("--adapter_scale", type=float, default=scale)


def add_projector_arguments(parser):
    parser.add_argument("--proj_type", default="auto", choices=["auto", "conv", "mlp"])
    parser.add_argument(
        "--proj_mlp_hidden",
        type=int,
        default=0,
        help="Hidden dimension of the MLP projector. Set to 0 to infer it from the checkpoint configuration.",
    )


def load_eval_model(args, device):
    """Restore the projector architecture before loading the adapter and projector weights."""
    checkpoint = torch.load(args.ckpt, map_location="cpu") if args.ckpt else None
    projector_type, hidden_dim = "conv", 256
    if checkpoint is not None:
        config = checkpoint.get("args", {})
        projector_type = args.proj_type if args.proj_type != "auto" else config.get("proj_type", "conv")
        hidden_dim = (
            args.proj_mlp_hidden if args.proj_mlp_hidden > 0 else int(config.get("proj_mlp_hidden", 256))
        )

    model = SeloV0Model(
        segformer_model=args.segformer_model,
        dino_model=args.dino_model,
        num_classes=args.num_classes,
        adapter_hidden_ratio=args.adapter_hidden_ratio,
        adapter_scale=args.adapter_scale,
        proj_type=projector_type,
        proj_mlp_hidden=hidden_dim,
    ).to(device)
    if checkpoint is not None:
        model.stage3_adapter.load_state_dict(checkpoint["stage3_adapter"])
        model.stage3_proj.load_state_dict(checkpoint["stage3_proj"])
    return model.eval(), projector_type, hidden_dim
