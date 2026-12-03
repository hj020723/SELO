"""GPU checks for Stage 3 CKA experiments."""

import subprocess
import sys

import torch


def check_gpu_or_exit(task: str) -> None:
    try:
        result = subprocess.run(["nvidia-smi"], check=True, text=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print("[GPU check failed] Could not run nvidia-smi.", file=sys.stderr)
        print(f"Error: {exc}", file=sys.stderr)
        hint = (
            "Check that the GPU is visible in this environment and that the NVIDIA driver and CUDA are working."
            if task == "training" else f"Run the {task} on a machine with GPU access."
        )
    else:
        first_line = result.stdout.splitlines()[0] if result.stdout else "nvidia-smi OK"
        print(f"[GPU check] {first_line}")
        if torch.cuda.is_available():
            return
        print("[GPU check failed] torch.cuda.is_available() == False", file=sys.stderr)
        hint = "Check that the selo Conda environment has a CUDA-enabled build of PyTorch and can access the GPU."

    print("Run these commands to check GPU availability:", file=sys.stderr)
    print("  nvidia-smi", file=sys.stderr)
    print('  python -c "import torch; print(torch.cuda.is_available())"', file=sys.stderr)
    print(hint, file=sys.stderr)
    raise SystemExit(1)
