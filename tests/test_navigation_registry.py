import json
from types import SimpleNamespace
import pytest
from supernav.web.navigation_registry import NavigationRegistry


def test_scoped_publication_and_path_rejection(tmp_path, monkeypatch):
    from supernav.web import navigation_registry as module

    root = tmp_path / "registry"
    root.mkdir()
    assets = tmp_path / "generated/a"
    assets.mkdir(parents=True)
    monkeypatch.setattr(
        module,
        "NavigationController",
        lambda path, python: SimpleNamespace(assets=path, process=None),
    )
    registry = NavigationRegistry(root, "python")
    for scene in ["../../etc", "a" * 12]:
        with pytest.raises(ValueError):
            registry.get(scene)
    record = root / ("a" * 12 + ".json")
    record.write_text(
        json.dumps({"job_id": "a" * 12, "status": "ready", "assets": str(assets)})
    )
    first = registry.get("a" * 12)
    assert first is registry.get("a" * 12)
    record.write_text(
        json.dumps({"job_id": "a" * 12, "status": "ready", "assets": "/etc"})
    )
    with pytest.raises(ValueError):
        registry.get("a" * 12)


def test_other_scene_run_prevents_concurrent_start(tmp_path):
    active = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
    registry = NavigationRegistry(tmp_path, "python", active)
    with pytest.raises(FileExistsError):
        registry.start(SimpleNamespace(), {})


def test_republication_keeps_active_run_cancellable(tmp_path, monkeypatch):
    from supernav.web import navigation_registry as module

    root = tmp_path / "registry"
    root.mkdir()
    monkeypatch.setattr(
        module,
        "NavigationController",
        lambda path, python: SimpleNamespace(assets=path, process=None),
    )
    registry = NavigationRegistry(root, "python")
    record = root / ("a" * 12 + ".json")

    def publish(generation):
        assets = tmp_path / generation
        assets.mkdir()
        record.write_text(
            json.dumps({"job_id": "a" * 12, "status": "ready", "assets": str(assets)})
        )

    publish("old")
    old = registry.get("a" * 12)
    old.process = SimpleNamespace(poll=lambda: None)
    publish("new")
    assert registry.get("a" * 12) is old
    old.process = None
    assert registry.get("a" * 12).assets == tmp_path / "new"
