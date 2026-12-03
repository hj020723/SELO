#!/usr/bin/env bash
# Shared by the GPU experiment launchers. Keep the caller's shell options.

resolve_conda() {
  CONDA_BIN="${CONDA_BIN:-}"
  if [[ -z "$CONDA_BIN" ]]; then
    if command -v conda >/dev/null 2>&1; then
      CONDA_BIN="$(command -v conda)"
    elif [[ -x "$HOME/miniconda3/bin/conda" ]]; then
      CONDA_BIN="$HOME/miniconda3/bin/conda"
    fi
  fi
}

require_conda() {
  resolve_conda
  if [[ ! -x "$CONDA_BIN" ]]; then
    echo "[$1] conda binary not found." >&2
    return 1
  fi
}

print_gpu_checks() {
  echo "Run these commands to check GPU availability:" >&2
  echo "  nvidia-smi" >&2
  echo '  python -c "import torch; print(torch.cuda.is_available())"' >&2
}

require_nvidia_smi() {
  if ! nvidia-smi >/dev/null 2>&1; then
    echo "[GPU check failed] Could not run nvidia-smi." >&2
    print_gpu_checks
    return 1
  fi
}

run_logged_command() {
  local label="$1"
  shift
  echo "[$label] command:"
  printf ' %q' "$@"
  echo
  "$@"
}
