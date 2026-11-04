#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
cd "$SUPERNAV_ROOT"
exec "$SUPERNAV_WEB_PYTHON" -m supernav web \
  --demo --host 0.0.0.0 --port "${SUPERNAV_WEB_PORT:-8765}" \
  --live-dir "$SUPERNAV_ROOT"/data/nav_artifacts/live \
  --visuals-root "$SUPERNAV_ROOT"/data/reproduction/habitat/bridge-visuals \
  --runs-root "$SUPERNAV_ROOT"/data/runs \
  --navigation-assets "$SUPERNAV_ROOT"/data/scanner/zoulang
