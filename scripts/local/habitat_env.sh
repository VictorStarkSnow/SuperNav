# Source this file from a shell where the SuperNav agent will run.
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
export HAB_GPU_DEVICE_ID=1
export SUPERNAV_LIVE_DIR="$SUPERNAV_ROOT"/data/nav_artifacts/live
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
