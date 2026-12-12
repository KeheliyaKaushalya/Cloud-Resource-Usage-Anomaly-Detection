"""Metric arithmetic, report integrity and validation-only regression checks."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_predictions, evaluate_bundle, evaluate_validation, metrics_table, write_report
from src.models import load_serving_bundle


@pytest.fixture(scope="module")
def bundle():
    return load_serving_bundle()


def test_known_confusion_matrix_and_metrics():
    result = evaluate_predictions([0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 1, 1], [.1, .2, .7, .3, .8, .9])
    m = result["metrics"]
    assert result["confusion_matrix"] == [[2, 1], [1, 2]]
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity"):
        assert m[key] == pytest.approx(2 / 3)
    assert m["false_positive_rate"] == pytest.approx(1 / 3)
    assert m["false_negative_rate"] == pytest.approx(1 / 3)
    assert m["roc_auc"] == pytest.approx(8 / 9)
    assert result["classification_report"]["Anomaly"]["support"] == 3


def test_perfect_and_reversed_anomaly_scores():
    y = [0, 0, 1, 1]
    perfect = evaluate_predictions(y, y, [-2, -1, 0, 1])["metrics"]
    reversed_scores = evaluate_predictions(y, y, [2, 1, 0, -1])["metrics"]
    assert perfect["roc_auc"] == perfect["pr_auc"] == perfect["average_precision"] == 1
    assert reversed_scores["roc_auc"] == 0
    assert reversed_scores["accuracy"] == 1  # ranking and decisions differ


def test_average_precision_is_not_trapezoidal_pr_auc():
    m = evaluate_predictions([0, 1], [1, 0], [1., 0.])["metrics"]
    assert m["average_precision"] == pytest.approx(.5)
    assert m["pr_auc"] == pytest.approx(.25)


def test_no_positive_predictions():
    m = evaluate_predictions([0, 0, 1], [0, 0, 0], [.1, .2, .3])["metrics"]
    assert m["precision"] == m["recall"] == m["f1"] == 0
    assert m["accuracy"] == pytest.approx(2/3)
    assert m["balanced_accuracy"] == .5
    assert m["false_negative_rate"] == 1


@pytest.mark.parametrize("y,pred,scores", [([], [], []), ([0, 1], [0], [0., 1.]),
    ([0, 1], [0, -1], [0., 1.]), ([0, 2], [0, 1], [0., 1.]),
    ([0, 0], [0, 0], [0., 1.]), ([0, 1], [0, 1], [0., np.nan]),
    ([0, 1], [0, 1], [0., np.inf]), ([[0], [1]], [0, 1], [0., 1.])])
def test_invalid_metric_inputs_rejected(y, pred, scores):
    with pytest.raises(ValueError):
        evaluate_predictions(y, pred, scores)


def test_stored_auc_not_used(bundle):
    altered = dict(bundle, validation_results={name: dict(result, auc=-99.)
                    for name, result in bundle['validation_results'].items()})
    assert evaluate_bundle(altered) == evaluate_bundle(bundle)


def test_recomputed_validation_metrics_match_saved_outputs(bundle, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('evaluation must never fit')
    for obj in [*bundle['models'].values(), bundle['preprocessor']['scaler'], bundle['preprocessor']['encoder']]:
        monkeypatch.setattr(obj, 'fit', fail)
    # Guard the actual scored row count, rather than assuming the caller uses validation.
    for model in bundle['models'].values():
        method = "decision_function" if type(model).__name__ == "IsolationForest" else "predict_proba"
        predict = getattr(model, method)
        def guarded(frame, predict=predict):
            assert len(frame) == bundle['split_metadata']['validation']['rows']
            return predict(frame)
        monkeypatch.setattr(model, method, guarded)
    actual = evaluate_validation(bundle)
    expected = evaluate_bundle(bundle)
    assert actual['partition'] == 'validation'
    assert actual['rows'] == 2160
    assert actual['anomaly_count'] == 180
    pd.testing.assert_frame_equal(metrics_table(actual), metrics_table(expected))


def test_changed_dataset_rejected(bundle, tmp_path):
    path = tmp_path / 'other.csv'
    path.write_text('not the training dataset')
    with pytest.raises(ValueError, match='fingerprint'):
        evaluate_validation(bundle, path)


def test_report_exports(bundle, tmp_path):
    report = evaluate_bundle(bundle)
    write_report(report, tmp_path)
    loaded = json.loads((tmp_path / 'validation_report.json').read_text())
    assert loaded == report
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'validation_metrics.csv', index_col='model'),
                                  metrics_table(report), check_exact=False)
