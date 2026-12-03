#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/experiments/dino_segformer_layer_match/anchor_common.sh"
run_anchor browser browser_anchor_server.py "$@"
