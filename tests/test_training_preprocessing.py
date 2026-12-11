"""Verify isolation of chronological partitions and fitted preprocessing."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.paths import DATA_DIR
from src.training_preprocessing import (CATEGORICAL, FEATURES, NUMERIC, SCALED,
                                        engineer_partition, prepare_training_data, split_by_time)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA_DIR / "cloud_dataset.csv")


@pytest.fixture(scope="module")
def bundle(raw):
    return prepare_training_data(raw)


def test_split_has_no_timestamp_overlap(raw):
    parts = split_by_time(raw)
    assert [len(p) for p in parts.values()] == [10080, 2160, 2160]
    assert parts['train'].Timestamp.max() < parts['validation'].Timestamp.min()
    assert parts['validation'].Timestamp.max() < parts['test'].Timestamp.min()
    assert sum(len(p) for p in parts.values()) == len(raw)


def test_only_training_is_resampled(raw, bundle):
    parts = split_by_time(raw)
    for name in ('validation', 'test'):
        assert len(bundle[f'X_{name}']) == len(parts[name])
        assert_series_equal(bundle[f'y_{name}'], parts[name].Anomaly_Label.reset_index(drop=True))
    counts = bundle['y_train'].value_counts()
    assert counts[0] == counts[1] == parts['train'].Anomaly_Label.value_counts().max()
    assert len(bundle['X_train_original']) == len(parts['train'])
    for col in CATEGORICAL:
        assert set(bundle['X_train'][col]) <= set(bundle['X_train_original'][col])


def test_heldout_changes_cannot_affect_training(raw, bundle):
    changed = raw.copy()
    boundary = split_by_time(raw)['validation'].Timestamp.min()
    mask = pd.to_datetime(changed.Timestamp) >= boundary
    changed.loc[mask, 'CPU_Usage'] = 999999.0
    changed.loc[mask, 'Workload_Type'] = 'unseen_workload'
    changed.loc[mask, 'Anomaly_Label'] = 1 - changed.loc[mask, 'Anomaly_Label']
    other = prepare_training_data(changed)
    assert_frame_equal(bundle['X_train'], other['X_train'])
    assert_series_equal(bundle['y_train'], other['y_train'])
    assert_series_equal(bundle['medians'], other['medians'])
    np.testing.assert_allclose(bundle['scaler'].mean_, other['scaler'].mean_)
    assert (other['X_validation']['Workload_Type'] == -1).all()


def test_scaler_is_fitted_to_original_training_features(raw, bundle):
    train = split_by_time(raw)['train']
    engineered = engineer_partition(train, bundle['medians'])
    np.testing.assert_allclose(bundle['scaler'].mean_, engineered[SCALED].mean())
    assert list(bundle['X_train'].columns) == FEATURES
    assert 'Anomaly_Label' not in FEATURES


def test_rolling_features_do_not_mix_users_or_use_future(raw, bundle):
    parts = split_by_time(raw)
    valid = parts['validation']
    features = engineer_partition(valid, bundle['medians'])
    for _, group in valid.groupby('User_ID'):
        rows = features.loc[group.index]
        expected = group.CPU_Usage.rolling(5, min_periods=1).mean()
        np.testing.assert_allclose(rows.cpu_rolling_mean, expected)
        assert rows.cpu_rolling_std.iloc[0] == 0
    altered = valid.copy()
    altered.loc[altered.Timestamp == altered.Timestamp.max(), 'CPU_Usage'] = 123456
    earlier = valid.Timestamp < valid.Timestamp.max()
    assert_frame_equal(features.loc[earlier], engineer_partition(altered, bundle['medians']).loc[earlier])


def test_missing_numeric_values_use_training_median(raw, bundle):
    valid = split_by_time(raw)['validation'].copy()
    valid.loc[valid.index[0], NUMERIC[0]] = np.nan
    features = engineer_partition(valid, bundle['medians'])
    assert features.loc[valid.index[0], NUMERIC[0]] == bundle['medians'][NUMERIC[0]]


def test_input_is_not_mutated(raw):
    original = raw.copy(deep=True)
    prepare_training_data(raw)
    assert_frame_equal(raw, original)


def test_duplicate_user_timestamp_is_rejected(raw):
    duplicate = raw.iloc[[0]].copy()
    duplicate['CPU_Usage'] += 1
    with pytest.raises(ValueError, match='duplicate user/timestamp'):
        split_by_time(pd.concat([raw, duplicate], ignore_index=True))
