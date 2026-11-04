#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
cd "$SUPERNAV_ROOT"
export PATH="$(dirname "$SUPERNAV_HABITAT_PYTHON"):$PATH"
export CUDA_HOME="$(dirname "$(dirname "$SUPERNAV_HABITAT_PYTHON")")"
export CUDACXX=$CUDA_HOME/bin/nvcc
export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
export CMAKE_PREFIX_PATH=$CUDA_HOME
export HABITAT_WITH_CUDA=ON HABITAT_WITH_BULLET="${HABITAT_WITH_BULLET:-ON}" HABITAT_BUILD_GUI_VIEWERS=OFF
export CMAKE_BUILD_PARALLEL_LEVEL=16
python -m pip install -v --no-build-isolation --no-deps .cache/habitat-gs \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=120 \
  --config-settings=cmake.define.CMAKE_PROJECT_esp_INCLUDE="$SUPERNAV_ROOT"/scripts/local/habitat-blackwell.cmake
