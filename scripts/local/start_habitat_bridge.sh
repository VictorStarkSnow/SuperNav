#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
cd "$SUPERNAV_ROOT"
source scripts/local/habitat_env.sh
exec "$SUPERNAV_HABITAT_PYTHON" -m supernav habitat-bridge --host 127.0.0.1 --port "${SUPERNAV_BRIDGE_PORT:-18911}"
