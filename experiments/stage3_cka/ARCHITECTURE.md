# SFDA Stage 3 CKA A1 architecture (trust-region training)

## 1. Reference implementation

- `experiments/stage3_cka/adapter_model.py`
- `experiments/stage3_cka/local_cka_loss.py`
- `experiments/stage3_cka/train.py`
- `experiments/stage3_cka/evaluate.py`
- `src/selo/models/segformer_backbone.py`
- `src/selo/models/dino_teacher.py`

## 2. Trainable and frozen parameters

Only `stage3_adapter` and `stage3_gate` are trainable. The SegFormer backbone and decoder and the DINO teacher are frozen.

After calling `model.train()`, the trainer keeps the backbone and decoder in `eval()` mode to disable dropout and other stochastic layers. Only `stage3_adapter` and `stage3_gate` stay in `train()` mode.

## 3. Stage 3 modules

**Adapter.** `BottleneckDWResidualAdapter` uses `1x1 reduce -> 3x3 depthwise -> GELU -> 1x1 expand`. The final `expand` layer starts with zero weights and bias, so the initial residual is zero.

**Gate.** `SpatialGate` uses `depthwise conv -> GroupNorm -> 1x1 proj -> sigmoid`. Its output is a spatial gate `g in [0,1]` with shape `[B,1,H,W]`. The default `bias_init=-4.0` makes the gate nearly closed at initialization.

## 4. Forward pass

`Stage3CKAModel.forward(...)` uses `adapter_enabled` to select the baseline or adapted path.

### 4.1 Baseline (`adapter_enabled=False`)

The baseline uses the raw stage 3 features for prediction (`f3_pred = f3_raw`) and alignment (`f3_align = f3_raw`). The adapter and gate contribute no update. The returned `logits` define the reference distribution `p0` for the output anchor.

### 4.2 Adapted (`adapter_enabled=True`)

1. Compute the residual and spatial gate: `delta = stage3_adapter(f3_raw)` and `g = stage3_gate(f3_raw)`. With `force_gate_one=1`, the model sets `g=1`.
2. Apply the gated update: `update = g * delta`. The residual scale (alpha) is fixed at 1.
3. Pass `f3_pred = f3_raw + update` to the decoder to compute logits.
4. Use `f3_align = f3_raw + g_align * delta` for alignment. When `gate_detach_for_align=1`, use `g_align = g.detach()`. Otherwise, use `g` directly.

Detaching the gate on the alignment path prevents `L_align` from directly increasing the gate value.

### 4.3 Main output keys

| Key | Value |
| --- | --- |
| `logits` | Decoder logits |
| `stage3_raw` | Raw stage 3 features |
| `delta` | Adapter residual |
| `gate` | Spatial gate |
| `update` | Gated residual |
| `stage3_adapt` | Prediction features (`f3_pred`) |
| `stage3_align` | Alignment features (`f3_align`) |
| `dino_feat` | Teacher features when `use_dino=True` |

## 5. DINO feature extraction

For `dino_layer < last`, the model reads `hidden_states[dino_layer]` before the final layer normalization (pre-LN). For `dino_layer == last`, it reads `last_hidden_state` after the final layer normalization (post-LN). The default experiment uses the last layer, `dino_layer=24`.

## 6. A1 loss

`total_loss = L_align + lambda_out * L_out + lambda_upd * L_upd`

### 6.1 Local CKA alignment (`L_align`)

The loss compares `stage3_align` with `dino_feat` in sampled windows. Each window tensor has shape `[B,S,N,C]`, with `S=10` windows and `N=window_size^2` tokens per window.

**Token centering is the only CKA preprocessing step.** Subtract the mean over tokens for each channel. The CKA calculation omits both token-wise and channel-wise L2 normalization.

```text
Xc = X - mean(X, dim=tokens)
Yc = Y - mean(Y, dim=tokens)
```

Form the Gram matrices and compute normalized HSIC:

```text
Gx = Xc @ Xc^T
Gy = Yc @ Yc^T
hsic = <Gx,Gy>
nx = ||Gx||_F
ny = ||Gy||_F
den = max(nx*ny, eps)
cka = hsic / den
```

Average the per-window losses: `L_align = mean(1 - cka_local_each)`.

### 6.2 Do-no-harm output anchor (`L_out`)

Compute baseline logits with gradients disabled, `logits0 = model(..., adapter_enabled=False)`. Compute adapted logits with gradients enabled, `logits1 = model(..., adapter_enabled=True)`.

At temperature `T = anchor_temperature`, the baseline distribution supplies a confidence weight for each location `u`. The exponent `gamma = anchor_conf_gamma` defaults to 1.0.

```text
p0 = softmax(logits0 / T)
conf = max_c p0(c|u)
conf = conf^gamma
```

Compute the confidence-weighted KL divergence and apply a squared hinge above the output threshold:

```text
kl_map = sum_c p0 * (log p0 - log_softmax(logits1/T))
out_metric = sum(conf * kl_map) / (sum(conf) + eps)
out_violation = relu(out_metric - delta_out)
L_out = out_violation^2
```

### 6.3 Update energy (`L_upd`)

Measure update energy relative to the raw feature energy, then apply a squared hinge above the update threshold:

```text
upd_metric = mean(update^2) / (mean(stage3_raw^2).detach() + eps)
upd_violation = relu(upd_metric - delta_upd)
L_upd = upd_violation^2
```

### 6.4 Selection diagnostics

The trainer logs `select_score` and `L_select` as zero for compatibility with earlier logs.

## 7. Dual updates (`lambda_out`, `lambda_upd`)

The trainer averages the detached metrics across the micro-steps used for gradient accumulation. It updates the dual variables at each optimizer step:

```text
lambda_out <- clip(lambda_out + dual_lr_out * (out_metric_avg - delta_out), 0, lambda_max)
lambda_upd <- clip(lambda_upd + dual_lr_upd * (upd_metric_avg - delta_upd), 0, lambda_max)
```

Checkpoints save and restore `lambda_out`, `lambda_upd`, `global_step`, `update_step`, `epoch`, `optimizer`, and `scaler`.

## 8. Local window sampling

Both `local_windows_total=10` and `local_windows_per_step=10` are fixed. The sampler scores windows using a self-similarity matrix (SSM) divergence map, then selects them with non-maximum suppression (NMS). The default IoU threshold is `0.2`.

The sampler normalizes features along the channel dimension to stabilize its divergence scores. The CKA loss uses token centering alone, as described in section 6.1.

## 9. Training log fields

The `MICRO` and `UPDATE` entries in `train.log` report the following fields.

| Field | Meaning |
| --- | --- |
| `align` | Alignment loss (`L_align`) |
| `out`, `upd` | Output penalty (`L_out`) and update penalty (`L_upd`) |
| `select`, `select_score` | Compatibility fields, both logged as zero |
| `div_mean` | Mean of the mismatch map used for window selection |
| `out_metric`, `upd_metric` | Raw constraint metrics |
| `out_violation`, `upd_violation` | Amount by which each metric exceeds its threshold, floored at zero |
| `lambda_out`, `lambda_upd` | Dual variables |
| `cka_local` | Mean local CKA |
| `gate_mean`, `gate_max` | Mean and maximum gate values |

A zero penalty is expected when its constraint is satisfied. The output penalty is zero when `out_metric <= delta_out`, and the update penalty is zero when `upd_metric <= delta_upd`.

## 10. mIoU reporting

Training steps primarily log CKA and constraint metrics. When `eval_every_epoch` is enabled, automatic evaluation computes mIoU at the end of the epoch. The trainer writes `EVAL-EPOCH e=... base=... adapt=... delta=...` to `train.log`.

Per-epoch evaluation files:

- `eval_by_epoch/epoch_xxx/summary.md`
- `eval_by_epoch/epoch_xxx/results.csv`
- `eval_by_epoch/epoch_xxx/eval.log`
- `eval_by_epoch/epoch_xxx/eval_metrics.json`

## 11. Output files

### Training logs and checkpoints

- `runs/stage3_cka/<run_id>/train.log`
- `runs/stage3_cka/<run_id>/adapter_epoch_XXX.pth`
- `runs/stage3_cka/<run_id>/adapter.pth`

### Diagnostic CSVs and plots

- `diagnostics/den_stats.csv`
- `diagnostics/local_cka_stats.csv`
- `diagnostics/window_sampling_stats.csv`
- `diagnostics/plots/den_min_trend.png`
- `diagnostics/plots/den_small_count_trend.png`
- `diagnostics/plots/local_cka_trend.png`
- `diagnostics/plots/select_score_trend.png`
- `diagnostics/plots/gate_mean_trend.png`
- `diagnostics/plots/gate_local_quantile_trend.png`
- `diagnostics/plots/update_rms_trend.png`
- `diagnostics/plots/suppression_ratio_trend.png`

### Detailed per-step diagnostics

- `diagnostics/heavy/step_*/grad_conflict.json`
- `diagnostics/heavy/step_*/window_metrics.csv`
- `diagnostics/heavy/step_*/cosine_matrix.csv`
- `diagnostics/heavy/step_*/gate_heatmap.png`
- `diagnostics/heavy/step_*/gate_overlay.png`
- `diagnostics/heavy/step_*/gate_selected_map.png`
- `diagnostics/heavy/step_*/gate_align_heatmap.png`
- `diagnostics/heavy/step_*/gate_align_overlay.png`
- `diagnostics/heavy/step_*/gate_align_selected_map.png`
- `diagnostics/heavy/step_*/*.png`

## 12. A1 training configuration

A1 uses trust-region training by default. The legacy objective `loss_local + lambda_update*loss_update + lambda_gate*loss_gate` is excluded from this implementation. Local CKA uses token centering without token-wise L2 normalization.
