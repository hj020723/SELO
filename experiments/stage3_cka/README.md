# SFDA Stage 3 CKA (DINOv3 L24, post-LN)

A stage 3 adapter modifies the SegFormer B5 feature map `F16` to align its token structure with DINOv3 layer 24. Training uses local centered kernel alignment (CKA), with configurable constraints on output drift and the size of the adapter update. Only training requires the DINO teacher. Evaluation and inference use the adapted SegFormer.

## Feature alignment

- Each training step uses 10 local windows. Both `local_windows_total=10` and `local_windows_per_step=10` are fixed.
- For each window, center the features along the token axis. The CKA calculation skips channel-axis centering and L2 normalization.
- Read the DINOv3 layer 24 features from `last_hidden_state`, after the final layer normalization.

## Loss

```text
loss_local = mean(1 - cka_local_each)
total_loss = loss_local + lambda_out * loss_out + lambda_upd * loss_upd
```

To compute CKA in each window, center the features across tokens, form the two N × N Gram matrices, and compute normalized HSIC.

## Run the experiment

Run the commands below from the repository root. The launch scripts use the `selo` Conda environment and check GPU access with `nvidia-smi`. They stop if CUDA is unavailable.

```bash
conda run -n selo python -m pip install -e '.[experiments]'
```

### Train

```bash
bash experiments/stage3_cka/run_train.sh
```

### Evaluate on the validation split

```bash
bash experiments/stage3_cka/run_eval.sh
```

Evaluation defaults to the `val` split and loads `runs/stage3_cka/v1/adapter.pth`. To evaluate another run, set `RUN_DIR` to its output directory or `CKPT` to a specific checkpoint file.

### Evaluate on the test split with external labels

```bash
SPLIT=test TEST_GT_DIR=/path/to/test_gt bash experiments/stage3_cka/run_eval.sh
```

If the test split has no ground-truth labels, evaluation completes with the status `No GT`.

Per-epoch measurements from earlier runs are available in the [Stage 3 CKA comparison](../../reports/stage3_cka_comparison.md).

## Output files

### Training log and checkpoint

- `runs/stage3_cka/<run_id>/train.log`
- `runs/stage3_cka/<run_id>/adapter.pth`

### Diagnostic CSVs

- `runs/stage3_cka/<run_id>/diagnostics/den_stats.csv`
- `runs/stage3_cka/<run_id>/diagnostics/local_cka_stats.csv`

### Training trend plots

- `runs/stage3_cka/<run_id>/diagnostics/plots/den_min_trend.png`
- `runs/stage3_cka/<run_id>/diagnostics/plots/den_small_count_trend.png`
- `runs/stage3_cka/<run_id>/diagnostics/plots/local_cka_trend.png`

### Detailed diagnostics

The trainer writes these files at scheduled intervals or when it detects an anomaly.

- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/grad_conflict.json`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/window_metrics.csv`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/cosine_matrix.csv`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/cosine_matrix.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/grad_norms.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/den_hist.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/den_sorted.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/cka_sorted.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/den_map.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/cka_map.png`
- `runs/stage3_cka/<run_id>/diagnostics/heavy/step_*/input_windows.png`
