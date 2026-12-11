"""Regression tests for fitted training/serving parity and artifact migration."""
import hashlib
import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.models import load_serving_bundle
from src.paths import DATA_DIR
from src.preprocess import preprocess_data, dashboard_features
from src.training_preprocessing import prepare_training_data, split_by_time


@pytest.fixture(scope='module')
def bundle():
    return load_serving_bundle()


def test_bundle_matches_training_and_validation_transforms(bundle):
    raw = pd.read_csv(DATA_DIR / 'cloud_dataset.csv')
    prepared = prepare_training_data(raw)
    parts = split_by_time(raw)
    p = bundle['preprocessor']
    for name, key in [('train', 'X_train_original'), ('validation', 'X_validation')]:
        actual = preprocess_data(parts[name], preprocessor=p).reset_index(drop=True)
        assert_frame_equal(actual, prepared[key])
    # No model predictions on the final test partition.
    assert bundle['dataset_sha256'] == hashlib.sha256((DATA_DIR / 'cloud_dataset.csv').read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert len(bundle['y_validation']) == len(parts['validation'])


def test_category_code_independent_of_batch_composition(metrics, bundle):
    raw = pd.DataFrame([metrics])
    extra = dict(metrics, User_ID='user_10', Workload_Type='Backup')
    p = bundle['preprocessor']
    first = preprocess_data(raw, preprocessor=p)
    second = preprocess_data(pd.DataFrame([metrics, extra]), preprocessor=p)
    assert_frame_equal(first, second.loc[[0]])


def test_unknown_user_does_not_refit_encoder(client, fake_model, metrics, bundle):
    metrics['User_ID'] = 'unseen-user'
    response = client.post('/predict', json=metrics)
    assert response.status_code == 200
    assert fake_model.inputs[0]['User_ID'].iloc[0] == -1
    assert 'unseen-user' not in bundle['preprocessor']['encoder'].categories_[1]


def test_api_and_dashboard_single_reading_parity(client, fake_model, metrics, bundle):
    assert client.post('/predict', json=metrics).status_code == 200
    expected = dashboard_features(pd.DataFrame([metrics]), preprocessor=bundle['preprocessor'])
    assert_frame_equal(fake_model.inputs[0], expected)


def test_inference_never_fits_transformations(monkeypatch, metrics, bundle):
    def fail(*args, **kwargs):
        raise AssertionError('fit must never run during inference')
    p = bundle['preprocessor']
    for obj in (p['encoder'], p['scaler']):
        monkeypatch.setattr(obj, 'fit', fail)
        monkeypatch.setattr(obj, 'fit_transform', fail)
    result = preprocess_data(pd.DataFrame([metrics]), preprocessor=p)
    assert np.isfinite(result.to_numpy()).all()


def test_incompatible_bundle_version_rejected(tmp_path, bundle):
    path = tmp_path / 'invalid.pkl'
    joblib.dump(dict(bundle, library_versions={}), path, compress=3)
    with pytest.raises(ValueError, match='library versions'):
        load_serving_bundle(path)


def test_validation_predictions_match_saved_results(bundle):
    raw = pd.read_csv(DATA_DIR / 'cloud_dataset.csv')
    validation = split_by_time(raw)['validation']
    X = preprocess_data(validation, preprocessor=bundle['preprocessor'])
    for name, model in bundle['models'].items():
        pred = model.predict(X)
        if name == 'Isolation Forest':
            pred = (pred == -1).astype(int)
            score = -model.decision_function(X)
        else:
            score = model.predict_proba(X)[:, 1]
        np.testing.assert_array_equal(pred, bundle['validation_results'][name]['preds'])
        np.testing.assert_allclose(score, bundle['validation_results'][name]['proba'])
