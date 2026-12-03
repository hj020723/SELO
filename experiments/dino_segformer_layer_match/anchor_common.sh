#!/usr/bin/env bash
# Both UIs use the same image, display and GPU options.
source "$ROOT_DIR/scripts/experiment_common.sh"

run_anchor() {
  local ui="$1" script_name="$2"
  local label="run_${ui}_anchor"
  local script_path="$ROOT_DIR/experiments/dino_segformer_layer_match/$script_name"
  shift 2
  local out_dir="${OUT_DIR:-$ROOT_DIR/runs/dino_segformer_layer_match/${ui}_picker}"
  local condition="${CONDITION:-night}" image_index="${IMAGE_INDEX:-0}"
  local host="${HOST:-0.0.0.0}" port="${PORT:-7860}"

  require_conda "$label"
  require_nvidia_smi
  mkdir -p "$out_dir"

  local -a cmd=(
    "$CONDA_BIN" run -n selo python -u "$script_path"
    --acdc_root "${ACDC_ROOT:-/mnt/d/ACDC}"
    --output_dir "$out_dir"
    --condition "$condition"
    --image_index "$image_index"
    --resize_short "${RESIZE_SHORT:-1072}"
    --square_crop_size "${SQUARE_CROP_SIZE:-1072}"
    --viz_grid_size "${VIZ_GRID_SIZE:-67}"
    --host "$host"
    --port "$port"
    --gpu_retry "${GPU_RETRY:-8}"
    --gpu_retry_sleep_sec "${GPU_RETRY_SLEEP_SEC:-2}"
  )
  if [[ "$ui" == gradio && -n "${BROWSE_ROOT:-}" ]]; then
    cmd+=(--browse_root "$BROWSE_ROOT")
  fi
  if [[ "${INCLUDE_REF:-0}" == 0 ]]; then
    cmd+=(--exclude_ref)
  else
    cmd+=(--include_ref)
  fi
  if [[ "${AMP:-1}" == 1 ]]; then
    cmd+=(--amp)
  fi
  if [[ "$ui" == browser && "${DRY_RUN:-0}" == 1 ]]; then
    cmd+=(--dry_run)
  fi

  echo "[$label] OUT_DIR=$out_dir"
  echo "[$label] HOST=$host PORT=$port CONDITION=$condition IMAGE_INDEX=$image_index"
  echo "[$label] SSH port forwarding (mac/local):"
  if [[ "$ui" == gradio ]]; then
    local ssh_user="${SSH_USER_HINT:-${USER:-<user>}}"
    local ssh_host="${SSH_HOST_HINT:-$(hostname -f 2>/dev/null || hostname)}"
    local ssh_port="${SSH_PORT_HINT:-22}"
    if [[ "$ssh_port" == 22 ]]; then
      echo "  ssh -L $port:localhost:$port $ssh_user@$ssh_host"
    else
      echo "  ssh -p $ssh_port -L $port:localhost:$port $ssh_user@$ssh_host"
    fi
    echo "  # Replace placeholders such as <user> and <server> with your SSH username and hostname."
  else
    echo "  ssh -L $port:localhost:$port <user>@<server>"
  fi
  run_logged_command "$label" "${cmd[@]}" "$@"
}
