"""Decision selection, score direction and holdout separation regressions."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_bundle, evaluate_test, evaluate_validation, metrics_table
from src.models import load_serving_bundle
from src.thresholds import (anomaly_scores, freeze_thresholds, select_threshold,
                            threshold_curve, threshold_predictions, validation_comparison,
                            validate_policy)


@pytest.fixture(scope="module")
def bundle():
    return load_serving_bundle()


def test_threshold_curve_matches_brute_force_with_ties():
    y = np.array([0, 1, 0, 1, 1, 0])
    s = np.array([.1, .8, .8, .5, .5, .1])
    curve = threshold_curve(y, s)
    assert len(curve) == len(np.unique(s)) + 1
    for row in curve.itertuples():
        pred = threshold_predictions(s, row.threshold)
        assert row.tp == np.sum((y == 1) & (pred == 1))
        assert row.fp == np.sum((y == 0) & (pred == 1))
        assert row.fn == np.sum((y == 1) & (pred == 0))
        assert row.tn == np.sum((y == 0) & (pred == 0))
    assert curve.iloc[0].tp == curve.iloc[0].fp == 0
    assert curve.iloc[-1].fn == curve.iloc[-1].tn == 0


def test_exact_boundary_and_negative_scores():
    np.testing.assert_array_equal(threshold_predictions([-1., -.5, 0., .5], -.5), [0, 1, 1, 1])


def test_optimum_includes_tied_scores_and_is_deterministic():
    y, s = [0, 0, 1, 1], [.1, .3, .7, .9]
    policy = select_threshold(y, s)
    assert policy['threshold'] == pytest.approx(.5)
    assert policy['f1'] == 1
    assert select_threshold(y[::-1], s[::-1]) == policy


def test_cost_objective_changes_tradeoff():
    y, s = [1, 0, 0, 0, 1], [.9, .8, .7, .6, .5]
    f1 = select_threshold(y, s)
    cost = select_threshold(y, s, objective='min_cost', fp_cost=1, fn_cost=10)
    assert f1['fn'] == 1 and f1['fp'] == 0
    assert cost['fn'] == 0 and cost['fp'] == 3


@pytest.mark.parametrize('y,s', [([], []), ([0,1], [.2]), ([0,0], [.1,.2]), ([0,2],[.1,.2]), ([0,1],[.1,np.nan])])
def test_invalid_selection_inputs(y,s):
    with pytest.raises(ValueError):
        select_threshold(y,s)


@pytest.mark.parametrize('cost', [0, -1, np.inf, np.nan])
def test_invalid_costs(cost):
    with pytest.raises(ValueError):
        threshold_curve([0,1],[.1,.2],fn_cost=cost)


def test_policy_reproduces_from_validation_only(bundle):
    reduced = {k: bundle[k] for k in ('y_validation','validation_results')}
    assert freeze_thresholds(reduced) == bundle['threshold_policy']
    default = metrics_table(evaluate_bundle(bundle, use_default=True))
    tuned = metrics_table(evaluate_bundle(bundle))
    assert (tuned.f1 >= default.f1).all()
    np.testing.assert_allclose(default.average_precision, tuned.average_precision)
    assert tuned.loc['Isolation Forest','fp'] < default.loc['Isolation Forest','fp']


def test_cost_comparison_does_not_mutate_active_policy(bundle):
    before = copy.deepcopy(bundle['threshold_policy'])
    comparison = validation_comparison(bundle, fn_cost=10)
    assert len(comparison) == 9
    assert bundle['threshold_policy'] == before
    assert set(comparison.rule) == {'model_default','validation_max_f1','illustrative_min_cost'}


def test_invalid_policy_rejected(bundle):
    with pytest.raises(ValueError, match='threshold policy'):
        validate_policy(dict(bundle, threshold_policy=None))
    policy = copy.deepcopy(bundle['threshold_policy'])
    policy['models']['Random Forest']['threshold'] = float('nan')
    with pytest.raises(ValueError, match='Invalid model threshold'):
        validate_policy(dict(bundle, threshold_policy=policy))


def test_single_and_batch_use_threshold_not_model_predict(client, fake_model, metrics, monkeypatch, prediction_service):
    def probabilities(frame):
        return np.tile([.55, .45], (len(frame),1))
    def fail(frame):
        raise AssertionError('model default predict must not be used')
    monkeypatch.setattr(fake_model,'predict_proba',probabilities)
    monkeypatch.setattr(fake_model,'predict',fail)
    monkeypatch.setattr(prediction_service, 'decision_threshold', .4)
    single = client.post('/predict', json=metrics).json()
    batch = client.post('/predict/batch',json={'metrics':[metrics]}).json()['results'][0]
    for result in (single,batch):
        assert result['prediction'] == 1
        assert result['confidence'] == pytest.approx(.45)
        assert result['decision_threshold'] == .4


def test_positive_probability_column_respects_class_order():
    class Reversed:
        classes_ = [1,0]
        def predict_proba(self, X):
            return np.array([[.9,.1]])
    assert anomaly_scores('Random Forest',Reversed(),None)[0] == .9


def test_isolation_score_direction():
    class IF:
        def decision_function(self,X):
            return np.array([.1,-.2])
    np.testing.assert_array_equal(anomaly_scores('Isolation Forest',IF(),None),[-.1,.2])


def test_holdout_scoring_is_explicit_and_never_tunes(bundle, monkeypatch, tmp_path):
    # Synthetic partitions: CI does not rescore the real held-out data.
    import hashlib
    from src import preprocess, training_preprocessing, evaluate, thresholds
    path = tmp_path / 'synthetic.csv'
    path.write_text('placeholder\n1\n')
    val = pd.DataFrame({'Anomaly_Label':[0,1], 'partition_marker':[0,0]})
    test = pd.DataFrame({'Anomaly_Label':[0,1], 'partition_marker':[1,1]})
    monkeypatch.setattr(training_preprocessing,'split_by_time',lambda raw:{'validation':val,'test':test})
    seen = []
    def transform(raw, **kwargs):
        seen.append(int(raw.partition_marker.iloc[0]))
        return raw
    monkeypatch.setattr(preprocess,'preprocess_data',transform)
    def scores(name,model,X):
        return np.array([0.,1.])
    monkeypatch.setattr(evaluate,'anomaly_scores',scores)
    def fail(*a,**k):
        raise AssertionError('must not tune or fit')
    monkeypatch.setattr(thresholds,'select_threshold',fail)
    synthetic = dict(
        bundle,
        dataset_sha256=hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        y_validation=[0, 1]
    )
    assert evaluate_validation(synthetic,path)['partition'] == 'validation'
    assert seen == [0]
    final = evaluate_test(synthetic,path)
    assert seen == [0,1]
    assert final['partition'] == 'test' and final['rows'] == 2
    assert final['decision_rule'] == 'validation_max_f1'
    assert final['models']['Random Forest']['threshold'] == bundle['threshold_policy']['models']['Random Forest']['threshold']


def test_committed_final_report_matches_frozen_artifact(bundle):
    import hashlib
    import json
    from src.models import SERVING_PATH
    from src.paths import PROJECT_ROOT
    report = json.loads((PROJECT_ROOT / 'reports' / 'test_report.json').read_text())
    assert report['bundle_sha256'] == hashlib.sha256(SERVING_PATH.read_bytes()).hexdigest()
    assert report['dataset_sha256'] == bundle['dataset_sha256']
    assert report['partition'] == 'test' and report['decision_rule'] == 'validation_max_f1'
    assert report['rows'] == bundle['split_metadata']['test']['rows']
    for name, result in report['models'].items():
        assert result['threshold'] == bundle['threshold_policy']['models'][name]['threshold']
        assert sum(sum(row) for row in result['confusion_matrix']) == report['rows']
