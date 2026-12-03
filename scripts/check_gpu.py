#!/usr/bin/env python3
"""Check the NVIDIA driver and PyTorch CUDA availability."""

import subprocess
import sys


def _gpu_error(message: str, error: Exception | None = None, *, check_driver: bool = True) -> int:
    print(f"[GPU check failed] {message}", file=sys.stderr)
    if error is not None:
        print(f"Error: {error}", file=sys.stderr)
    print("Check GPU availability with:", file=sys.stderr)
    if check_driver:
        print("  nvidia-smi", file=sys.stderr)
    print('  python -c "import torch; print(torch.cuda.is_available())"', file=sys.stderr)
    return 1


def main() -> int:
    try:
        result = subprocess.run(["nvidia-smi"], check=True, text=True, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return _gpu_error("Could not run nvidia-smi.", exc)

    if result.stdout:
        print("[check_gpu] nvidia-smi OK")
        print("[check_gpu] " + result.stdout.splitlines()[0])

    try:
        import torch
    except (ImportError, OSError, RuntimeError) as exc:
        return _gpu_error("Could not import PyTorch.", exc, check_driver=False)

    if not torch.cuda.is_available():
        return _gpu_error("torch.cuda.is_available() returned False.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
