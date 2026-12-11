"""Shared feature formulas and integration adapters, independent of model accuracy."""
import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.feature_engineering import FEATURES, LEGACY_API_PROFILE, TRAINING_PROFILE, engineer_features
from src.paths import OUTPUTS_DIR
from src.preprocess import dashboard_features, preprocess_data
from src.training_preprocessing import engineer_partition, NUMERIC


def test_timestamp_aliases_and_feature_schema(metrics):
    raw = pd.DataFrame([metrics])
    original = raw.copy(deep=True)
    first = engineer_features(raw)
    second = engineer_features(raw.rename(columns={'timestamp': 'Timestamp'}))
    assert_frame_equal(first, second)
    assert_frame_equal(raw, original)
    assert list(first.columns) == FEATURES
    assert first.iloc[0].Workload_Type == metrics['Workload_Type']
    assert first.iloc[0].User_ID == metrics['User_ID']


@pytest.mark.parametrize('case', ['both', 'neither', 'missing'])
def test_invalid_timestamp_contract(metrics, case):
    raw = pd.DataFrame([metrics])
    if case == 'both':
        raw['Timestamp'] = raw['timestamp']
    elif case == 'neither':
        raw = raw.drop(columns='timestamp')
    else:
        raw['timestamp'] = None
    with pytest.raises(ValueError, match='[Tt]imestamp'):
        engineer_features(raw)


def test_canonical_profile_rolling_is_per_user_and_causal(metrics):
    rows = [dict(metrics, User_ID=user, CPU_Usage=cpu, timestamp=f'2026-04-27T10:{minute:02d}:00')
            for minute in range(6) for user, cpu in [('a', 10 + minute*10), ('b', 100)]]
    raw = pd.DataFrame(rows).iloc[::-1]
    features = engineer_features(raw, profile=TRAINING_PROFILE)
    assert features.loc[features.User_ID == 'a', 'cpu_rolling_mean'].tolist() == [10, 15, 20, 25, 30, 40]
    assert features.loc[features.User_ID == 'b', 'cpu_rolling_mean'].tolist() == [100]*6
    early = raw.loc[raw.timestamp < '2026-04-27T10:05:00']
    assert_frame_equal(engineer_features(early), features.loc[features.index.isin(early.index)])


def test_training_adapter_matches_shared_features(metrics):
    raw = pd.DataFrame([metrics, dict(metrics, CPU_Usage=25, timestamp='2026-04-27T10:35:00')])
    partition = raw.rename(columns={'timestamp':'Timestamp'})
    partition['Timestamp'] = pd.to_datetime(partition.Timestamp)
    partition['Anomaly_Label'] = [0, 1]
    medians = partition[NUMERIC].median()
    expected = engineer_features(partition, profile=TRAINING_PROFILE)
    assert_frame_equal(engineer_partition(partition, medians), expected)


def test_legacy_api_adapter_matches_request_features(client, fake_model, metrics):
    second = dict(metrics, CPU_Usage=20, User_ID='another', timestamp='2026-04-27T10:35:00')
    raw = pd.DataFrame([metrics, second])
    response = client.post('/predict/batch', json={'metrics':[metrics, second]})
    assert response.status_code == 200
    expected = preprocess_data(raw)
    assert_frame_equal(fake_model.inputs[0], expected)
    assert expected.cpu_rolling_mean.tolist() == pytest.approx([85.5, 52.75])
    unencoded = engineer_features(raw, profile=LEGACY_API_PROFILE)
    np.testing.assert_allclose(expected.cpu_mem_ratio, unencoded.cpu_mem_ratio)


@pytest.fixture(scope='module')
def saved_transforms():
    scaler = joblib.load(OUTPUTS_DIR / 'preprocessed_data.pkl')['scaler']
    encoders = {name: joblib.load(OUTPUTS_DIR / f'encoder_{name}.pkl')
                for name in ['User_ID', 'Workload_Type']}
    return encoders, scaler


def test_dashboard_uses_actual_features_and_saved_transforms(metrics, saved_transforms):
    encoders, scaler = saved_transforms
    metrics.update(User_ID='user_1', Workload_Type='Web_Service')
    raw = pd.DataFrame([metrics])
    scaled = dashboard_features(raw, encoders=encoders, scaler=scaler)
    assert list(scaled.columns) == FEATURES
    values = dict(zip(FEATURES, scaler.inverse_transform(scaled)[0]))
    assert values['cpu_rolling_mean'] == pytest.approx(metrics['CPU_Usage'])
    assert values['mem_rolling_mean'] == pytest.approx(metrics['Memory_Usage'])
    assert values['cpu_rolling_std'] == pytest.approx(0, abs=1e-8)
    assert values['hour'] == pytest.approx(10)
    assert values['day_of_week'] == pytest.approx(0, abs=1e-8)
    assert values['cpu_mem_ratio'] == pytest.approx(85.5 / (70.2 + 1e-5))
    assert values['net_disk_ratio'] == pytest.approx(90.1 / (150.3 + 1e-5))
    for name in encoders:
        assert values[name] == pytest.approx(encoders[name].transform([metrics[name]])[0], abs=1e-8)
    models = joblib.load(OUTPUTS_DIR / 'model_results.pkl')
    for bundle in models.values():
        assert bundle['model'].predict(scaled).shape == (1,)


def test_dashboard_rejects_unknown_categories(metrics, saved_transforms):
    encoders, scaler = saved_transforms
    metrics.update(User_ID='not-in-training', Workload_Type='Web_Service')
    with pytest.raises(ValueError):
        dashboard_features(pd.DataFrame([metrics]), encoders=encoders, scaler=scaler)


def test_dashboard_rejects_mismatched_schema(metrics, saved_transforms):
    encoders, scaler = saved_transforms
    metrics.update(User_ID='user_1', Workload_Type='Web_Service')
    with pytest.raises(ValueError, match='schema'):
        dashboard_features(pd.DataFrame([metrics]), encoders=encoders, scaler=scaler,
                           feature_names=FEATURES[:-1])
