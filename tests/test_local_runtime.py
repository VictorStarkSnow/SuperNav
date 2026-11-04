from supernav.local_runtime import environment_python


def test_environment_python_override_and_conda_root(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPERNAV_CONDA_ROOT", str(tmp_path))
    monkeypatch.delenv("SUPERNAV_G1_PYTHON", raising=False)
    assert environment_python("supernav-g1") == str(
        tmp_path / "envs/supernav-g1/bin/python"
    )
    monkeypatch.setenv("SUPERNAV_G1_PYTHON", "/custom/g1/python")
    assert environment_python("supernav-g1") == "/custom/g1/python"
