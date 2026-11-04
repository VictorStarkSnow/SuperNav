"""Interpreter locations for the optional source-checkout simulation tools."""

import os
from pathlib import Path


def environment_python(name: str) -> str:
    """Resolve a dedicated environment without coupling it to one user's home."""
    overrides = {
        "supernav": "SUPERNAV_WEB_PYTHON",
        "habitat-gs": "SUPERNAV_HABITAT_PYTHON",
        "supernav-go2": "SUPERNAV_GO2_PYTHON",
        "supernav-g1": "SUPERNAV_G1_PYTHON",
    }
    value = os.environ.get(
        overrides.get(name, "SUPERNAV_" + name.upper().replace("-", "_") + "_PYTHON")
    )
    if value:
        return value
    conda_root = Path(
        os.environ.get("SUPERNAV_CONDA_ROOT", str(Path.home() / "miniconda3"))
    )
    return str(conda_root / "envs" / name / "bin" / "python")
