"""Search is chronological, reproducible and never promotes or scores holdout data."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pipelines import hyperparameter_search as tuning
from pipelines.data_ingestion import TrainingInput, ingest_training_data
from src.build_serving_bundle import TrainingConfig
from src.models import SERVING_PATH, load_serving_bundle
from src.paths import DATA_DIR, PROJECT_ROOT
from src.training_preprocessing import split_by_time

DATA = DATA_DIR / 'cloud_dataset.csv'
SMALL_GRID = {
    'Random Forest': [dict(rf_estimators=5, rf_max_depth=3), dict(rf_estimators=7, rf_max_depth=3)],
    'XGBoost': [dict(xgb_estimators=5, xgb_max_depth=3)],
    'Isolation Forest': [dict(if_estimators=5)],
}


def test_folds_expand_without_timestamp_overlap():
    train = split_by_time(pd.read_csv(DATA))['train']
    a, b = tuning.expanding_folds(train)
    assert [len(a['train']), len(a['validation']), len(b['train']), len(b['validation'])] == [5040, 2520, 7560, 2520]
    for fold in (a, b):
        assert fold['train'].Timestamp.max() < fold['validation'].Timestamp.min()
    assert set(a['train'].index) | set(a['validation'].index) == set(b['train'].index)
    assert set(b['train'].index) | set(b['validation'].index) == set(train.index)


def test_single_class_fold_rejected():
    train = split_by_time(pd.read_csv(DATA))['train'].assign(Anomaly_Label=0)
    with pytest.raises(ValueError, match='both classes'):
        tuning.expanding_folds(train)


def test_short_fold_rejected():
    train = split_by_time(pd.read_csv(DATA))['train'].iloc[:10]
    with pytest.raises(ValueError, match='four distinct'):
        tuning.expanding_folds(train)


def test_fold_transforms_fitted_only_to_own_training_rows():
    train = split_by_time(pd.read_csv(DATA))['train']
    fold = tuning.expanding_folds(train)[0]
    original = tuning.prepare_partitions(fold)
    changed = dict(fold, validation=fold['validation'].assign(CPU_Usage=9999, User_ID='never_seen'))
    other = tuning.prepare_partitions(changed)
    np.testing.assert_array_equal(original['scaler'].mean_, other['scaler'].mean_)
    pd.testing.assert_series_equal(original['medians'], other['medians'])
    pd.testing.assert_frame_equal(original['X_train'], other['X_train'])
    assert set(other['X_validation']['User_ID']) == {-1}
    assert 'X_test' not in other


def test_search_ignores_outer_partitions_and_retains_first_tie(monkeypatch):
    source = ingest_training_data(DATA)
    monkeypatch.setattr(tuning, 'GRID', SMALL_GRID)
    seen = []
    original = tuning.prepare_partitions
    def observe(fold, **kwargs):
        assert set(fold) == {'train', 'validation'}
        assert fold['validation'].Timestamp.max() < pd.Timestamp('2025-07-01T16:48:00')
        seen.append(fold['train'].Timestamp.max())
        return original(fold, **kwargs)
    monkeypatch.setattr(tuning, 'prepare_partitions', observe)
    monkeypatch.setattr(tuning, 'fit_model', lambda *args: None)
    monkeypatch.setattr(tuning, 'anomaly_scores', lambda name, model, X: np.zeros(len(X)))
    config, report = tuning.search(source)
    frame = source.frame.copy()
    frame.loc[pd.to_datetime(frame.Timestamp) >= pd.Timestamp('2025-07-01T16:48:00'), 'CPU_Usage'] = 9999
    other, repeat = tuning.search(TrainingInput(frame, source.sha256, source.quality))
    assert len(seen) == 4
    assert config == other and report == repeat
    assert config.rf_estimators == 5
    assert sum(t['selected'] for t in report['trials']) == 3
    assert report['test_scored'] is False


def test_search_actual_candidate_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, 'GRID', SMALL_GRID)
    before = SERVING_PATH.read_bytes()
    archived = (PROJECT_ROOT / 'reports' / 'test_report.json').read_bytes()
    path = tuning.run_search(DATA, tmp_path)
    report = json.loads((path / 'search_report.json').read_text())
    candidate = path / report['candidate_path']
    bundle = load_serving_bundle(candidate / 'serving_bundle.pkl')
    manifest = json.loads((candidate / 'manifest.json').read_text())
    assert report['selected_config'] == bundle['training_config'] == manifest['training_config']
    assert report['dataset_sha256'] == manifest['dataset_sha256'] == bundle['dataset_sha256']
    assert not report['promoted'] and not report['test_scored'] and not manifest['test_scored']
    assert hashlib.sha256((candidate / 'manifest.json').read_bytes()).hexdigest() == report['candidate_manifest_sha256']
    assert hashlib.sha256((path / 'search_trials.csv').read_bytes()).hexdigest() == report['trials_csv_sha256']
    assert len(pd.read_csv(path / 'search_trials.csv')) == 4
    assert all(len(trial['folds']) == 2 for trial in report['trials'])
    for name in SMALL_GRID:
        trials = [t for t in report['trials'] if t['model'] == name]
        assert next(t for t in trials if t['selected']) == max(trials, key=lambda t: t['mean_average_precision'])
    assert SERVING_PATH.read_bytes() == before
    assert (PROJECT_ROOT / 'reports' / 'test_report.json').read_bytes() == archived


def test_failed_candidate_leaves_no_search(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, 'search', lambda *a, **k: (TrainingConfig(), {}))
    def fail(*args):
        raise RuntimeError('simulated failure')
    monkeypatch.setattr(tuning, 'run_training_snapshot', fail)
    with pytest.raises(RuntimeError, match='simulated failure'):
        tuning.run_search(DATA, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_cli_returns_failure_for_missing_data(tmp_path):
    assert tuning.main(['--data', str(tmp_path / 'missing.csv'), '--output-dir', str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == []
