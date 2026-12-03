#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_PATH="${ROOT_DIR}/experiments/stage3_cka/evaluate.py"

ACDC_ROOT="${ACDC_ROOT:-/mnt/d/ACDC}"
RUN_ID="${RUN_ID:-v1}"
SPLIT="${SPLIT:-val}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/runs/stage3_cka/${RUN_ID}}"
CKPT="${CKPT:-${RUN_DIR}/adapter.pth}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/eval_${SPLIT}}"
TEST_GT_DIR="${TEST_GT_DIR:-}"

source "$ROOT_DIR/scripts/experiment_common.sh"
require_conda run_eval
require_nvidia_smi

mkdir -p "${OUT_DIR}"

CMD=(
  "${CONDA_BIN}" run -n selo python -u "${SCRIPT_PATH}"
  --acdc_root "${ACDC_ROOT}"
  --split "${SPLIT}"
  --resize 1080
  --ckpt "${CKPT}"
  --output_dir "${OUT_DIR}"
)

if [ -n "${TEST_GT_DIR}" ]; then
  CMD+=(--test_gt_dir "${TEST_GT_DIR}")
fi

echo "[run_eval] OUT_DIR=${OUT_DIR}"
run_logged_command run_eval "${CMD[@]}" "$@"
