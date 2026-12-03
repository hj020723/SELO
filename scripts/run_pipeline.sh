#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACDC_ROOT="${ACDC_ROOT:-/mnt/d/ACDC}"
EXP_ID="${EXP_ID:-ep1-k16}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/runs/${EXP_ID}}"
QUAL_DIR="${QUAL_DIR:-${RUN_DIR}/qual}"
RESULTS_CSV="${RESULTS_CSV:-${RUN_DIR}/results.csv}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-5}"
TRAIN_RESIZE="${TRAIN_RESIZE:-1072}"
CROP_SIZE="${CROP_SIZE:-${TRAIN_RESIZE}}"
EVAL_RESIZE="${EVAL_RESIZE:-1080}"

# Training anchor overlays
DIAG_ANCHOR_EVERY="${DIAG_ANCHOR_EVERY:-1}"     # 0 disables
DIAG_ANCHOR_DIR="${DIAG_ANCHOR_DIR:-}"           # empty -> output_dir/diag_train_anchors
DIAG_ANCHOR_MAX="${DIAG_ANCHOR_MAX:-0}"         # 0 -> unlimited
DIAG_ANCHOR_PER_CALL="${DIAG_ANCHOR_PER_CALL:-1}"

# Post-training diagnostics
RUN_POST_DIAG="${RUN_POST_DIAG:-1}"
POST_DIAG_SPLIT="${POST_DIAG_SPLIT:-train}"      # train|val|test
POST_DIAG_DATA_MODE="${POST_DIAG_DATA_MODE:-train_aug}"  # train_aug|full_frame
POST_DIAG_STEPS="${POST_DIAG_STEPS:-0}"          # <=0 runs all
POST_DIAG_SAVE_ANCHORS_N="${POST_DIAG_SAVE_ANCHORS_N:-12}"
POST_DIAG_DIR="${POST_DIAG_DIR:-${RUN_DIR}/diag_signal}"

if [ ! -d "${ACDC_ROOT}" ]; then
  echo "[run_pipeline.sh] ACDC_ROOT does not exist: ${ACDC_ROOT}" >&2
  exit 1
fi

if [[ "${DEVICE}" == cuda ]]; then
  "${PYTHON}" "${ROOT_DIR}/scripts/check_gpu.py"
fi

mkdir -p "${RUN_DIR}" "${QUAL_DIR}"

common_args=(
  --acdc_root "${ACDC_ROOT}"
  --device "${DEVICE}"
  --adapter_hidden_ratio 1
  --adapter_scale 1
)
if [[ -n "${SEGFORMER_MODEL:-}" ]]; then
  common_args+=(--segformer_model "${SEGFORMER_MODEL}")
fi
if [[ -n "${DINO_MODEL:-}" ]]; then
  common_args+=(--dino_model "${DINO_MODEL}")
fi

affinity_args=(
  --affinity_tau 0.2
  --affinity_anchors 256
  --affinity_candidates 4096
  --affinity_kcenter_top_m 1500
  --affinity_per_image 1
)

"${PYTHON}" -m selo.cli.train "${common_args[@]}" "${affinity_args[@]}" \
  --output_dir "${RUN_DIR}" \
  --seed 1 \
  --epochs "${EPOCHS}" \
  --resize "${TRAIN_RESIZE}" \
  --crop_size "${CROP_SIZE}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --grad_accum_steps "${GRAD_ACCUM_STEPS:-4}" \
  --workers "${WORKERS:-4}" \
  --proj_warmup_steps 0 \
  --lr_proj_after_warmup 1e-4 \
  --proj_type mlp \
  --proj_mlp_hidden 256 \
  --affinity_k 7 \
  --diag_anchor_every "${DIAG_ANCHOR_EVERY}" \
  --diag_anchor_dir "${DIAG_ANCHOR_DIR}" \
  --diag_anchor_max "${DIAG_ANCHOR_MAX}" \
  --diag_anchor_per_call "${DIAG_ANCHOR_PER_CALL}" \
  --lambda_aff 1.0 \
  --amp

"${PYTHON}" -m selo.cli.evaluate "${common_args[@]}" \
  --split val \
  --resize "${EVAL_RESIZE}" \
  --output_dir "${RUN_DIR}" \
  --qual_dir "${QUAL_DIR}" \
  --ckpt "${RUN_DIR}/adapter.pth" \
  --exp_id "${EXP_ID}" \
  --seed 1 \
  --epochs "${EPOCHS}" \
  --results_path "${RESULTS_CSV}"

if [[ "${RUN_POST_DIAG}" == 1 ]]; then
  "${PYTHON}" -m selo.cli.diagnose "${common_args[@]}" "${affinity_args[@]}" \
    --split "${POST_DIAG_SPLIT}" \
    --data_mode "${POST_DIAG_DATA_MODE}" \
    --mode full \
    --conditions fog night rain snow \
    --resize "${EVAL_RESIZE}" \
    --crop_size "${CROP_SIZE}" \
    --batch_size 1 \
    --workers 0 \
    --steps "${POST_DIAG_STEPS}" \
    --save_anchors_n "${POST_DIAG_SAVE_ANCHORS_N}" \
    --ckpt "${RUN_DIR}/adapter.pth" \
    --affinity_k "${POST_DIAG_K:-16}" \
    --proj_type auto \
    --output_dir "${POST_DIAG_DIR}"
fi
