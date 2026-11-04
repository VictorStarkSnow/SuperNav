#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
cd "$SUPERNAV_ROOT"
exec "$SUPERNAV_WEB_PYTHON" -m supernav run \
  --experiment habitat-geo-based-executor --instructions configs/local/smoke-tasks.json \
  --task-ids synthetic-red-cube --arms default --dry-run \
  --output-dir "data/runs/config-smoke-$(date +%Y%m%d-%H%M%S)"
