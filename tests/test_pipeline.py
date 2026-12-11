"""Tests for the existing inference preprocessing pipeline, not Airflow/training."""
import numpy as np
import pandas as pd
import pytest

from src.preprocess import FEATURE_ORDER, REQUIRED_COLUMNS, SCALED, preprocess_data
from src.models import load_serving_bundle


def raw_features(source):
    p = load_serving_bundle()["preprocessor"]
    result = preprocess_data(source, preprocessor=p)
    result[SCALED] = p["scaler"].inverse_transform(result[SCALED])
    return result


@pytest.mark.parametrize("field", REQUIRED_COLUMNS)
def test_missing_column_is_rejected(metrics, field):
    del metrics[field]
    with pytest.raises(KeyError, match=field):
        preprocess_data(pd.DataFrame([metrics]))


def test_single_row_feature_values_and_input_immutability(metrics):
    source = pd.DataFrame([metrics])
    original = source.copy(deep=True)
    result = raw_features(source)
    pd.testing.assert_frame_equal(source, original)
    assert list(result.columns) == FEATURE_ORDER
    assert result.shape == (1, len(FEATURE_ORDER))
    row = result.iloc[0]
    assert row["hour"] == pytest.approx(10)
    assert row["day_of_week"] == pytest.approx(0, abs=1e-8)
    assert row["cpu_rolling_mean"] == pytest.approx(85.5)
    assert row["mem_rolling_mean"] == pytest.approx(70.2)
    assert row["cpu_rolling_std"] == pytest.approx(0, abs=1e-8)
    assert row["cpu_mem_ratio"] == pytest.approx(85.5 / (70.2 + 1e-5))
    assert row["net_disk_ratio"] == pytest.approx(90.1 / (150.3 + 1e-5))
    assert np.isfinite(result.to_numpy()).all()


def test_rolling_statistics_use_chronological_rows(metrics):
    rows = [dict(metrics, CPU_Usage=cpu, Memory_Usage=mem,
                 timestamp=f"2026-04-27T10:{minute:02d}:00")
            for cpu, mem, minute in [(10, 20, 0), (20, 40, 5), (30, 60, 10), (40, 80, 15)]]
    source = pd.DataFrame([rows[i] for i in [2, 0, 3, 1]])
    result = raw_features(source)
    assert result["CPU_Usage"].tolist() == pytest.approx([10, 20, 30, 40])
    assert result["cpu_rolling_mean"].tolist() == pytest.approx([10, 15, 20, 25])
    assert result["cpu_rolling_std"].tolist() == pytest.approx([0, 2**0.5 * 5, 10, np.std([10,20,30,40], ddof=1)])
    assert result["mem_rolling_mean"].tolist() == pytest.approx([20, 30, 40, 50])


def test_zero_denominators_produce_finite_ratios(metrics):
    metrics.update(Memory_Usage=0, Disk_IO=0)
    result = preprocess_data(pd.DataFrame([metrics]))
    assert np.isfinite(result[["cpu_mem_ratio", "net_disk_ratio"]].to_numpy()).all()
