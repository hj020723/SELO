"""Train the stage 3 adapter by distilling local DINO affinities."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from selo.cli._common import add_model_arguments
from selo.cli._visualization import draw_anchors
from selo.datasets import ACDCDataset
from selo.datasets.acdc import denormalize_image
from selo.losses import LocalAffinityKLLoss
from selo.models import SeloV0Model
from selo.runtime import resolve_device, setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="SELO v0 training")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--acdc_root", type=str, required=True)
    parser.add_argument("--conditions", nargs="+", default=["fog", "night", "rain", "snow"])
    parser.add_argument("--resize", type=int, default=540)
    parser.add_argument("--crop_size", type=int, default=512)

    add_model_arguments(parser)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_proj", type=float, default=1e-4)
    parser.add_argument("--proj_warmup_steps", type=int, default=0,
                        help="Train only the projector for the first N steps, then train the adapter. The projector freezes after warmup by default. Set to 0 to skip warmup.")
    parser.add_argument(
        "--lr_proj_after_warmup",
        type=float,
        default=None,
        help="Projector learning rate after warmup. Omit this option or use a nonpositive value to freeze the projector.",
    )
    parser.add_argument("--proj_type", type=str, default="mlp", choices=["conv", "mlp"])
    parser.add_argument("--proj_mlp_hidden", type=int, default=256,
                        help="Hidden dimension of the two-layer MLP projector (1x1 convolutions).")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--weight_decay_proj", type=float, default=None,
                        help="Weight decay for the projector. Defaults to --weight_decay.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_grad_norm_proj", type=float, default=None,
                        help="Maximum gradient norm for the projector. Defaults to --max_grad_norm.")
    parser.add_argument("--amp", action="store_true", help="Use mixed precision (float16 on CUDA, bfloat16 on CPU).")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    parser.add_argument("--affinity_k", type=int, default=5)
    parser.add_argument("--affinity_tau", type=float, default=0.1)
    parser.add_argument("--lambda_aff", type=float, default=1.0)
    parser.add_argument("--affinity_anchors", type=int, default=512)
    parser.add_argument("--affinity_candidates", type=int, default=0,
                        help="Number of candidates for two-stage anchor sampling (e.g., 4096). Set to 0 to use --affinity_anchors.")
    parser.add_argument("--affinity_kcenter_top_m", type=int, default=0,
                        help="Use greedy k-center sampling to select anchors from the M lowest-entropy candidates. Set to 0 to disable k-center sampling.")
    parser.add_argument("--affinity_per_image", type=int, default=1,
                        help="Set to 1 to select anchors independently for each image (recommended). Set to 0 to select shared anchors using the mean entropy across the batch.")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="SELO")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_group", type=str, default="")
    parser.add_argument("--wandb_run_name", type=str, default="")

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--diag_anchor_every", type=int, default=0,
                        help="Save anchor overlays every N global training steps. Set to 0 to disable.")
    parser.add_argument("--diag_anchor_dir", type=str, default="",
                        help="Directory for anchor overlays. Leave empty to use output_dir/diag_train_anchors.")
    parser.add_argument("--diag_anchor_max", type=int, default=0,
                        help="Maximum number of anchor overlays to save across all steps. Set to 0 for no limit.")
    parser.add_argument("--diag_anchor_per_call", type=int, default=1,
                        help="Number of images per batch to save each time anchor diagnostics run (recommended: 1).")
    return parser.parse_args()


def _gradient_l2_norm(parameters) -> float:
    sum_squared_norms = None
    for parameter in parameters:
        if parameter.grad is None:
            continue
        squared_norm = parameter.grad.detach().float().pow(2).sum()
        sum_squared_norms = squared_norm if sum_squared_norms is None else (sum_squared_norms + squared_norm)
    if sum_squared_norms is None:
        return 0.0
    return float(sum_squared_norms.sqrt().item())


def _format_learning_rate(learning_rate: float) -> str:
    if learning_rate == 0.0:
        return "0.0"
    return f"{learning_rate:.6g}"


def main():
    args = parse_args()
    device = resolve_device(args.device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("selo_v0", output_dir / "train.log")
    logger.info("Args: " + " ".join(f"{key}={value}" for key, value in vars(args).items()))

    anchor_dir = None
    overlay_interval = max(0, int(args.diag_anchor_every))
    max_overlays = max(0, int(args.diag_anchor_max))
    overlays_per_batch = max(0, int(args.diag_anchor_per_call))
    if overlay_interval > 0 and overlays_per_batch > 0:
        anchor_dir = Path(args.diag_anchor_dir) if args.diag_anchor_dir else (output_dir / "diag_train_anchors")
        anchor_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"[diag] save train anchors every={overlay_interval} per_call={overlays_per_batch} "
            f"max={max_overlays if max_overlays > 0 else 'inf'} dir={anchor_dir}"
        )
    wandb_run = None
    if args.wandb:
        try:
            import wandb
        except ImportError as exc:
            raise SystemExit("W&B logging requires wandb. Install it with 'python -m pip install wandb'.") from exc
        init_kwargs = {"project": args.wandb_project}
        if args.wandb_entity:
            init_kwargs["entity"] = args.wandb_entity
        if args.wandb_group:
            init_kwargs["group"] = args.wandb_group
        if args.wandb_run_name:
            init_kwargs["name"] = args.wandb_run_name
        wandb_run = wandb.init(config=vars(args), **init_kwargs)

    dataset = ACDCDataset(
        root=args.acdc_root,
        split="train",
        conditions=args.conditions,
        resize=args.resize,
        crop_size=(args.crop_size, args.crop_size),
    )

    model = SeloV0Model(
        segformer_model=args.segformer_model,
        dino_model=args.dino_model,
        num_classes=args.num_classes,
        adapter_hidden_ratio=args.adapter_hidden_ratio,
        adapter_scale=args.adapter_scale,
        proj_type=args.proj_type,
        proj_mlp_hidden=int(args.proj_mlp_hidden),
    ).to(device)
    model.requires_grad_(False)

    loss_fn = LocalAffinityKLLoss(
        k=args.affinity_k,
        tau=args.affinity_tau,
        anchors=args.affinity_anchors,
        candidates=(args.affinity_candidates if int(args.affinity_candidates) > 0 else args.affinity_anchors),
        kcenter_top_m=int(args.affinity_kcenter_top_m),
        per_image=(int(args.affinity_per_image) > 0),
    )
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    scaler = GradScaler(device=device.type, enabled=args.amp and device.type == "cuda")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", drop_last=True,
    )
    accumulation_steps = max(1, args.grad_accum_steps)
    effective_batch_size = args.batch_size * accumulation_steps
    logger.info(f"Using batch_size={args.batch_size}, grad_accum_steps={args.grad_accum_steps}, "
                f"effective_batch={effective_batch_size}")
    base_adapter_lr = float(args.lr)
    base_projector_lr = float(args.lr if args.lr_proj is None else args.lr_proj)
    adapter_weight_decay = float(args.weight_decay)
    projector_weight_decay = float(args.weight_decay if args.weight_decay_proj is None else args.weight_decay_proj)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.stage3_adapter.parameters(),
                "lr": base_adapter_lr,
                "weight_decay": adapter_weight_decay,
            },
            {
                "params": model.stage3_proj.parameters(),
                "lr": base_projector_lr,
                "weight_decay": projector_weight_decay,
            },
        ],
    )

    warmup_steps = max(0, int(args.proj_warmup_steps))
    projector_lr_after_warmup = args.lr_proj_after_warmup
    if projector_lr_after_warmup is not None:
        projector_lr_after_warmup = float(projector_lr_after_warmup)
        if projector_lr_after_warmup <= 0.0:
            projector_lr_after_warmup = None
    effective_warmup_steps = warmup_steps
    if effective_warmup_steps > 0 and (effective_warmup_steps % accumulation_steps) != 0:
        rounded_warmup_steps = (
            (effective_warmup_steps + accumulation_steps - 1) // accumulation_steps
        ) * accumulation_steps
        logger.info(
            f"[sched] proj_warmup_steps={effective_warmup_steps} is not a multiple of grad_accum_steps={accumulation_steps}. "
            f"Rounding up to {rounded_warmup_steps} to avoid accumulating gradients across training phases."
        )
        effective_warmup_steps = rounded_warmup_steps

    adapter_lr = base_adapter_lr
    projector_lr = base_projector_lr
    phase_name = "joint"

    def set_training_phase(name: str):
        nonlocal adapter_lr, projector_lr, phase_name

        if name not in {"warmup_proj", "train_adapter", "joint"}:
            raise ValueError(f"unknown phase: {name}")

        model.stage3_adapter.requires_grad_(name != "warmup_proj")
        model.stage3_proj.requires_grad_(name != "train_adapter" or projector_lr_after_warmup is not None)
        adapter_lr = 0.0 if name == "warmup_proj" else base_adapter_lr
        projector_lr = (projector_lr_after_warmup or 0.0) if name == "train_adapter" else base_projector_lr

        optimizer.param_groups[0]["lr"] = adapter_lr
        optimizer.param_groups[1]["lr"] = projector_lr
        optimizer.zero_grad(set_to_none=True)

        phase_name = name
        trainable_names = [
            parameter_name
            for parameter_name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        logger.info(
            f"[phase] {phase_name} | lr_adapter={_format_learning_rate(adapter_lr)} lr_proj={_format_learning_rate(projector_lr)} "
            f"| trainable={', '.join(trainable_names)}"
        )

    if effective_warmup_steps > 0:
        set_training_phase("warmup_proj")
        if projector_lr_after_warmup is None:
            logger.info(f"[sched] warmup_steps={warmup_steps} (effective={effective_warmup_steps}). After warmup, freeze the projector and train only the adapter.")
        else:
            logger.info(
                f"[sched] warmup_steps={warmup_steps} (effective={effective_warmup_steps}). After warmup, train both the adapter and the projector | "
                f"proj lr={_format_learning_rate(float(projector_lr_after_warmup))}"
            )
    else:
        set_training_phase("joint")

    start_time = time.time()
    model.train()
    global_step = 0
    best_affinity_loss = None
    saved_overlays = 0
    for epoch in range(args.epochs):
        progress = tqdm(loader, desc=f"Epoch {epoch}", file=sys.stdout)
        for step, batch in enumerate(progress):
            if effective_warmup_steps > 0:
                target_phase = "warmup_proj" if global_step < effective_warmup_steps else "train_adapter"
                if target_phase != phase_name:
                    set_training_phase(target_phase)
            should_log = (step % args.log_every == 0)
            save_overlay = (
                anchor_dir is not None
                and global_step % overlay_interval == 0
                and (max_overlays <= 0 or saved_overlays < max_overlays)
            )
            images = batch["image"].to(device)

            with autocast(device_type=device.type, dtype=amp_dtype, enabled=args.amp):
                # Skip stage 4 and the decoder to avoid retaining their gradients.
                outputs = model(images, use_dino=True, compute_logits=False)
                stage3_features = outputs["stage3_adapt"]
                projected_features = model.stage3_proj(stage3_features)
                dino_features = outputs["dino_feat"]
                affinity_stats = None
                affinity_debug = None
                if save_overlay:
                    affinity_loss, affinity_stats, affinity_debug = loss_fn(
                        projected_features, dino_features, return_stats=True, return_debug=True
                    )
                elif should_log:
                    affinity_loss, affinity_stats = loss_fn(projected_features, dino_features, return_stats=True)
                else:
                    affinity_loss = loss_fn(projected_features, dino_features, return_stats=False)
                weighted_loss = affinity_loss * args.lambda_aff

            scaler.scale(weighted_loss / accumulation_steps).backward()

            if save_overlay:
                selected_anchors = affinity_debug["selected_anchors"].numpy()  # [B,M,2]

                paths = batch.get("path", ["unknown"] * int(images.shape[0]))
                conditions = batch.get("condition", ["unknown"] * int(images.shape[0]))
                num_to_save = min(int(images.shape[0]), int(overlays_per_batch))
                if max_overlays > 0:
                    num_to_save = min(num_to_save, max(0, max_overlays - saved_overlays))

                for image_index in range(num_to_save):
                    condition = (
                        conditions[image_index] if isinstance(conditions, (list, tuple)) else str(conditions)
                    )
                    condition_dir = anchor_dir / str(condition)
                    condition_dir.mkdir(parents=True, exist_ok=True)
                    name = Path(paths[image_index]).name if image_index < len(paths) else f"idx{image_index}"
                    rgb_image = denormalize_image(images[image_index])
                    anchor_overlay = draw_anchors(rgb_image, selected_anchors[image_index], affinity_debug["hw"])
                    overlay_path = condition_dir / f"gs{global_step:07d}_e{epoch:02d}_s{step:05d}_{name}"
                    anchor_overlay.save(overlay_path)
                    saved_overlays += 1

            if epoch == 0 and step == 0:
                input_height, input_width = images.shape[-2:]
                dino_height, dino_width = outputs["dino_grid"]
                logger.info(
                    "Stage3 shape: " + str(tuple(outputs["stage3_raw"].shape))
                )
                logger.info(
                    f"Alignment: input={input_height}x{input_width}, stage3={stage3_features.shape[-2:]} "
                    f"dino={dino_height}x{dino_width}"
                )

            if should_log:
                progress.set_postfix(loss=f"{weighted_loss.item():.4f}")
                with torch.no_grad():
                    raw_features = outputs["stage3_raw"].detach()
                    adapted_features = outputs["stage3_adapt"].detach()
                    base_rms = float(raw_features.float().pow(2).mean().sqrt().item())
                    delta_rms = float((adapted_features - raw_features).float().pow(2).mean().sqrt().item())
                    delta_over_base = float(delta_rms / (base_rms + 1e-12))

                gradient_scale = float(scaler.get_scale())
                adapter_grad_norm = _gradient_l2_norm(model.stage3_adapter.parameters()) / max(
                    gradient_scale, 1e-12
                )
                projector_grad_norm = _gradient_l2_norm(model.stage3_proj.parameters()) / max(
                    gradient_scale, 1e-12
                )
                with torch.no_grad():
                    adapter_scale = model.stage3_adapter.scale.detach().float()
                    adapter_scale_mean = float(adapter_scale.mean().item())
                    adapter_scale_max = float(adapter_scale.abs().max().item())

                logger.info(f"STEP {epoch} {step} LOSS {weighted_loss.item():.6f}")
                logger.info(
                    f"DBG {epoch} {step} "
                    f"base_rms={base_rms:.6f} delta_rms={delta_rms:.6f} delta/base={delta_over_base:.6f} "
                    f"g_adapter={adapter_grad_norm:.6f} g_proj={projector_grad_norm:.6f} "
                    f"adapter_scale(mean)={adapter_scale_mean:.6f} adapter_scale(|max|)={adapter_scale_max:.6f} "
                    f"lr_adapter={_format_learning_rate(adapter_lr)} lr_proj={_format_learning_rate(projector_lr)}"
                )
                logger.info(
                    f"AFF {epoch} {step} "
                    f"tau={affinity_stats['tau']:g} candidates={affinity_stats['candidates']} anchors={affinity_stats['anchors']} "
                    f"(req a={affinity_stats.get('anchors_req','?')} c={affinity_stats.get('candidates_req','?')} grid={affinity_stats.get('grid_total','?')}) "
                    f"k2={affinity_stats['k2']} "
                    f"sim_s(mean/std/max)={affinity_stats.get('sim_s_mean', float('nan')):.4f}/"
                    f"{affinity_stats.get('sim_s_std', float('nan')):.4f}/"
                    f"{affinity_stats.get('sim_s_max', float('nan')):.4f} "
                    f"sim_t(mean/std/max)={affinity_stats.get('sim_t_mean', float('nan')):.4f}/"
                    f"{affinity_stats.get('sim_t_std', float('nan')):.4f}/"
                    f"{affinity_stats.get('sim_t_max', float('nan')):.4f} "
                    f"p_t_max={affinity_stats['p_t_max']:.4f} p_t_ent={affinity_stats['p_t_ent']:.4f} "
                    f"p_s_max={affinity_stats['p_s_max']:.4f} p_s_ent={affinity_stats['p_s_ent']:.4f}"
                )
                if best_affinity_loss is None or weighted_loss.item() < best_affinity_loss:
                    best_affinity_loss = float(weighted_loss.item())
                if wandb_run is not None:
                    wandb.log(
                        {
                            "loss": float(weighted_loss.item()),
                            "epoch": epoch,
                            "step": step,
                            "global_step": global_step,
                            "phase": phase_name,
                            "lr_adapter": adapter_lr,
                            "lr_proj": projector_lr,
                            "lambda_aff": args.lambda_aff,
                            "best_train_aff_kl": best_affinity_loss,
                            "dbg/base_rms": base_rms,
                            "dbg/delta_rms": delta_rms,
                            "dbg/delta_over_base": delta_over_base,
                            "dbg/g_adapter": adapter_grad_norm,
                            "dbg/g_proj": projector_grad_norm,
                            "dbg/adapter_scale": adapter_scale_mean,
                            "aff/p_t_max": float(affinity_stats["p_t_max"]),
                            "aff/p_t_ent": float(affinity_stats["p_t_ent"]),
                            "aff/p_s_max": float(affinity_stats["p_s_max"]),
                            "aff/p_s_ent": float(affinity_stats["p_s_ent"]),
                        },
                        step=global_step,
                    )

            if (step + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                # Clip adapter/proj separately (proj may have different threshold).
                torch.nn.utils.clip_grad_norm_(model.stage3_adapter.parameters(), args.max_grad_norm)
                max_projector_grad_norm = (
                    args.max_grad_norm if args.max_grad_norm_proj is None else float(args.max_grad_norm_proj)
                )
                torch.nn.utils.clip_grad_norm_(model.stage3_proj.parameters(), max_projector_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            global_step += 1

    logger.info(f"Training done. elapsed_sec={time.time() - start_time:.1f}")
    adapter_checkpoint = {
        "stage3_adapter": model.stage3_adapter.state_dict(),
        "stage3_proj": model.stage3_proj.state_dict(),
        "args": vars(args),
    }
    torch.save(adapter_checkpoint, output_dir / "adapter.pth")
    logger.info(f"Saved checkpoint: {output_dir / 'adapter.pth'}")
    if wandb_run is not None:
        if best_affinity_loss is not None:
            wandb_run.summary["best_train_aff_kl"] = float(best_affinity_loss)
        wandb_run.finish()


if __name__ == "__main__":
    main()
