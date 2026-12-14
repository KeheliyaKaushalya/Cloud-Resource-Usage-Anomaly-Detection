"""Version lifecycle tests with real serialized bundles and isolated SQLite."""
import json
import shutil
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from pipelines.model_registry import main
from src.model_registry import Registry, digest, load_serving_snapshot
from src.models import SERVING_PATH, load_serving_bundle
from src.evaluate import evaluate_bundle, write_report
from src.build_serving_bundle import save_bundle
from src.paths import PROJECT_ROOT


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    """Different bytes, same actual trained model, policy and validation data."""
    path = tmp_path_factory.mktemp("registry-candidates") / "candidate"
    path.mkdir()
    bundle = load_serving_bundle()
    bundle["registry_test_marker"] = "candidate"
    save_bundle(bundle, path / "serving_bundle.pkl")
    report = evaluate_bundle(bundle)
    report["bundle_sha256"] = digest((path / "serving_bundle.pkl").read_bytes())
    write_report(report, path)
    manifest = {"schema_version": 1, "run_id": path.name, "status": "completed", "role": "candidate",
                "scored_partition": "validation", "test_scored": False, "promoted": False,
                "dataset_sha256": bundle["dataset_sha256"], "training_config": bundle.get("training_config"),
                "library_versions": bundle["library_versions"], "threshold_policy": bundle["threshold_policy"], "files": {name: digest((path / name).read_bytes()) for name in
                ("serving_bundle.pkl", "validation_report.json", "validation_metrics.csv")}}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture
def registry(tmp_path):
    reg = Registry(tmp_path / "space and #" / "registry.sqlite3")
    reg.initialize()
    return reg


def test_initialization_preserves_baseline(registry):
    version = digest(SERVING_PATH.read_bytes())
    assert registry.status()["active_version"] == version
    assert registry.load_active()[1] == version
    assert registry.history()[0]["action"] == "initialize"
    with pytest.raises(ValueError, match="already initialized"):
        registry.initialize()
    assert len(registry.history()) == 1


def test_register_is_idempotent_and_does_not_promote(registry, candidate):
    original = registry.status()["active_version"]
    new = registry.register(candidate)
    assert new != original
    assert registry.register(candidate) == new
    assert registry.status()["active_version"] == original
    assert len(registry.status()["versions"]) == 2
    assert [e["action"] for e in registry.history()] == ["initialize", "register"]


def test_promotion_and_rollback_with_audit(registry, candidate):
    old = registry.status()["active_version"]
    new = registry.register(candidate)
    comparison = registry.compare(new)
    assert comparison["partition"] == "validation"
    assert comparison["rows"] == 2160
    assert comparison["eligible"]
    assert all(c["passed"] for c in comparison["checks"].values())
    registry.promote(new, expected_active=old, reason="Reviewed equal metrics")
    assert registry.load_active()[1] == new
    event = registry.history()[-1]
    assert event["previous_version"] == old and event["comparison_json"] == comparison
    assert registry.rollback(expected_active=new, reason="Restore baseline") == old
    assert registry.load_active()[1] == old
    assert registry.history()[-1]["action"] == "rollback"


def test_stale_and_blank_approval_rejected(registry, candidate):
    old = registry.status()["active_version"]
    new = registry.register(candidate)
    with pytest.raises(ValueError, match="changed"):
        registry.promote(new, expected_active=new, reason="Stale")
    with pytest.raises(ValueError, match="reason"):
        registry.promote(new, expected_active=old, reason="  ")
    with pytest.raises(ValueError, match="already active"):
        registry.promote(old, expected_active=old, reason="Same")
    with pytest.raises(ValueError, match="No previous"):
        registry.rollback(expected_active=old, reason="No prior deployment")
    assert registry.status()["active_version"] == old
    assert len(registry.history()) == 2


@pytest.mark.parametrize("filename", ["serving_bundle.pkl", "validation_report.json", "validation_metrics.csv"])
def test_tampered_candidate_rejected(registry, candidate, tmp_path, filename):
    copy = tmp_path / candidate.name
    shutil.copytree(candidate, copy)
    with (copy / filename).open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        registry.register(copy)
    assert len(registry.status()["versions"]) == 1


def test_invalid_manifest_rejected(registry, candidate, tmp_path):
    copy = tmp_path / candidate.name
    shutil.copytree(candidate, copy)
    path = copy / "manifest.json"
    data = json.loads(path.read_text())
    data["test_scored"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="validation-only"):
        registry.register(copy)


def test_lower_performing_candidate_is_blocked(registry, candidate, tmp_path):
    copy = tmp_path / candidate.name
    shutil.copytree(candidate, copy)
    bundle = load_serving_bundle(copy / "serving_bundle.pkl")
    # Frozen policy deliberately predicts all normal; use actual validation data.
    import numpy as np
    bundle["threshold_policy"]["models"]["Random Forest"]["threshold"] = float(np.nextafter(1., np.inf))
    save_bundle(bundle, copy / "serving_bundle.pkl")
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["threshold_policy"] = bundle["threshold_policy"]
    report = evaluate_bundle(bundle)
    report["bundle_sha256"] = digest((copy / "serving_bundle.pkl").read_bytes())
    write_report(report, copy)
    for name in manifest["files"]:
        manifest["files"][name] = digest((copy / name).read_bytes())
    manifest_path.write_text(json.dumps(manifest))
    old = registry.status()["active_version"]
    new = registry.register(copy)
    assert not registry.compare(new)["eligible"]
    with pytest.raises(ValueError, match="gate failed"):
        registry.promote(new, expected_active=old, reason="Attempt unsafe promotion")
    assert registry.status()["active_version"] == old
    assert len(registry.history()) == 2


def test_changed_dataset_rejected(registry, candidate, tmp_path):
    file = tmp_path / "changed.csv"
    file.write_bytes((PROJECT_ROOT / "data/cloud_dataset.csv").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        Registry(registry.path, file).register(candidate)
    assert len(registry.status()["versions"]) == 1


def test_corrupted_active_bytes_fail_closed(registry, monkeypatch):
    with sqlite3.connect(registry.path) as db:
        db.execute("UPDATE versions SET bundle=?", (b"corrupted",))
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(registry.path))
    with pytest.raises(ValueError, match="checksum"):
        with TestClient(create_app()):
            pytest.fail("Corrupt artifact must prevent startup")


def test_unconfigured_and_missing_registry(monkeypatch, tmp_path):
    assert load_serving_snapshot()[1:] == (digest(SERVING_PATH.read_bytes()), "legacy")
    missing = tmp_path / "missing.sqlite3"
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(missing))
    with pytest.raises(sqlite3.OperationalError):
        load_serving_snapshot()
    assert not missing.exists()


def test_running_service_pins_version_and_database_history(registry, candidate, monkeypatch, metrics):
    old = registry.status()["active_version"]
    new = registry.register(candidate)
    monkeypatch.setenv("MODEL_REGISTRY_PATH", str(registry.path))
    with TestClient(create_app()) as first:
        assert first.get("/model/info").json()["bundle_sha256"] == old
        assert first.post("/predict", json=metrics).status_code == 200
        registry.promote(new, expected_active=old, reason="Reviewed")
        assert first.get("/model/info").json()["bundle_sha256"] == old
        assert first.post("/predict", json=metrics).status_code == 200
    with TestClient(create_app()) as second:
        info = second.get("/model/info").json()
        assert info["bundle_sha256"] == new and info["model_source"] == "registry"
        assert second.post("/predict?explain=true", json=metrics).status_code == 200
        assert second.post("/predict/batch", json={"metrics": [metrics]}).status_code == 200
        assert [row["bundle_sha256"] for row in second.get("/predictions").json()["items"]] == [new, new, old, old]
        registry.rollback(expected_active=new, reason="Rollback")
        assert second.get("/model/info").json()["bundle_sha256"] == new
    with TestClient(create_app()) as third:
        assert third.get("/model/info").json()["bundle_sha256"] == old


def test_audit_failure_rolls_back_pointer(registry, candidate, monkeypatch):
    old = registry.status()["active_version"]
    new = registry.register(candidate)
    def fail(*args, **kwargs):
        raise RuntimeError("audit write failed")
    monkeypatch.setattr(registry, "_event", fail)
    with pytest.raises(RuntimeError, match="audit write"):
        registry.promote(new, expected_active=old, reason="Reviewed")
    assert registry.status()["active_version"] == old
    assert len(registry.history()) == 2


def test_cli_status_and_unknown_version(registry, capsys):
    assert main(["--registry", str(registry.path), "status"]) == 0
    assert json.loads(capsys.readouterr().out)["active_version"] == registry.status()["active_version"]
    assert main(["--registry", str(registry.path), "compare", "a" * 64]) == 1
    assert "Unknown registered version" in capsys.readouterr().err


def test_concurrent_approvals_cannot_both_succeed(registry, candidate):
    from concurrent.futures import ThreadPoolExecutor
    old = registry.status()["active_version"]
    new = registry.register(candidate)
    def approve():
        try:
            registry.promote(new, expected_active=old, reason="Reviewed")
            return True
        except ValueError as exc:
            assert "changed" in str(exc)
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: approve(), range(2))) == [False, True]
    assert registry.status()["active_version"] == new
    assert [e["action"] for e in registry.history()].count("promote") == 1


def test_rollback_corrupted_target_keeps_current_version(registry, candidate):
    old = registry.status()["active_version"]
    new = registry.register(candidate)
    registry.promote(new, expected_active=old, reason="Reviewed")
    with sqlite3.connect(registry.path) as db:
        db.execute("UPDATE versions SET bundle=? WHERE version=?", (b"corrupted", old))
    with pytest.raises(ValueError, match="checksum"):
        registry.rollback(expected_active=new, reason="Restore")
    assert registry.status()["active_version"] == new
    assert registry.history()[-1]["action"] == "promote"
