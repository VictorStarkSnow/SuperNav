# Shared defaults for source-checkout commands. Individual interpreters may be overridden.
SUPERNAV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export SUPERNAV_CONDA_ROOT="${SUPERNAV_CONDA_ROOT:-$HOME/miniconda3}"
export SUPERNAV_WEB_PYTHON="${SUPERNAV_WEB_PYTHON:-$SUPERNAV_CONDA_ROOT/envs/supernav/bin/python}"
export SUPERNAV_HABITAT_PYTHON="${SUPERNAV_HABITAT_PYTHON:-$SUPERNAV_CONDA_ROOT/envs/habitat-gs/bin/python}"
export SUPERNAV_GO2_PYTHON="${SUPERNAV_GO2_PYTHON:-$SUPERNAV_CONDA_ROOT/envs/supernav-go2/bin/python}"
export SUPERNAV_G1_PYTHON="${SUPERNAV_G1_PYTHON:-$SUPERNAV_CONDA_ROOT/envs/supernav-g1/bin/python}"
