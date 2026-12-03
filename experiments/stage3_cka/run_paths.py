"""Default output directory shared by the Stage 3 experiment commands."""

import os
from pathlib import Path


def default_run_dir() -> Path:
    run_id = os.environ.get("RUN_ID") or "v1"
    return Path(__file__).resolve().parents[2] / "runs" / "stage3_cka" / run_id
