#!/usr/bin/env bash
# Preserve the original click-to-select command.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_browser_anchor.sh" "$@"
