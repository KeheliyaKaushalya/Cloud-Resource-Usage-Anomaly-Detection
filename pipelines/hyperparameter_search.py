"""Select hyperparameters on chronological training folds and publish an isolated candidate."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
from tempfile import mkdtemp
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pipelines.data_ingestion import ingest_training_data
from pipelines.model_training import run_training_snapshot
from src.build_serving_bundle import TrainingConfig, fit_model
from src.models import library_versions
from src.paths import DATA_DIR, OUTPUTS_DIR
from src.thresholds import anomaly_scores
from src.training_preprocessing import TARGET, prepare_partitions, split_by_time

SEARCH_DIR = OUTPUTS_DIR / 'leakage_free' / 'hyperparameter_search'
log = logging.getLogger(__name__)

# Reference configuration first; exact ties retain it. Contamination is fixed
# because it only shifts Isolation Forest scores, not their ranking.
GRID = {
    'Random Forest': [dict(rf_estimators=n, rf_max_depth=d) for n, d in
                      [(200, 15), (100, 8), (100, 15), (300, 20)]],
    'XGBoost': [dict(xgb_estimators=n, xgb_max_depth=d, xgb_learning_rate=r) for n, d, r in
                [(300, 6, .05), (100, 3, .1), (200, 4, .05), (300, 4, .1)]],
    'Isolation Forest': [dict(if_estimators=n) for n in (200, 100, 300)],
}


def expanding_folds(train):
    """Two expanding folds, keeping entire timestamp groups together."""
    times = sorted(train.Timestamp.unique())
    if len(times) < 4:
        raise ValueError('Search needs at least four distinct training timestamps')
    first, second = times[len(times)//2], times[3*len(times)//4]
    folds = [
        {'train': train.loc[train.Timestamp < first].copy(),
         'validation': train.loc[(train.Timestamp >= first) & (train.Timestamp < second)].copy()},
        {'train': train.loc[train.Timestamp < second].copy(),
         'validation': train.loc[train.Timestamp >= second].copy()},
    ]
    for fold in folds:
        for name, frame in fold.items():
            counts = frame[TARGET].value_counts()
            if len(counts) != 2 or (name == 'train' and counts.min() < 2):
                raise ValueError(f'Each search fold {name} needs both classes (at least two each in train)')
    return folds


def search(source, *, random_state=42):
    """Select each model by mean fold average precision, not holdout scores."""
    base = TrainingConfig(random_state=random_state)
    folds = expanding_folds(split_by_time(source.frame)['train'])
    # Fit transforms and resampling separately per fold, not per configuration.
    prepared = [prepare_partitions(fold, random_state=random_state) for fold in folds]
    selected, trials = {}, []
    for name, candidates in GRID.items():
        model_trials = []
        for i, params in enumerate(candidates):
            config = replace(base, **params)
            scores = []
            for data in prepared:
                model = fit_model(name, data, config)
                score = anomaly_scores(name, model, data['X_validation'])
                y = data['y_validation']
                scores.append({'average_precision': float(average_precision_score(y, score)),
                               'roc_auc': float(roc_auc_score(y, score))})
            ap = [fold['average_precision'] for fold in scores]
            trial = {'model': name, 'candidate': i, 'parameters': dict(params),
                     'folds': scores, 'mean_average_precision': float(np.mean(ap)),
                     'std_average_precision': float(np.std(ap)),
                     'mean_roc_auc': float(np.mean([f['roc_auc'] for f in scores]))}
            model_trials.append(trial)
            log.info('%s candidate %d mean AP %.8f', name, i, trial['mean_average_precision'])
        best = max(model_trials, key=lambda trial: trial['mean_average_precision'])
        selected.update(best['parameters'])
        for trial in model_trials:
            trial['selected'] = trial is best
        trials.extend(model_trials)
    config = replace(base, **selected)
    report = {'schema_version': 1, 'dataset_sha256': source.sha256,
              'library_versions': library_versions(), 'random_state': random_state,
              'selection_metric': 'mean_average_precision', 'tie_break': 'first_candidate_in_grid',
              'search_partition': 'original_training_only', 'test_scored': False,
              'folds': [data['split_metadata'] for data in prepared],
              'trials': trials, 'selected_config': asdict(config)}
    return config, report


def run_search(data_path=DATA_DIR / 'cloud_dataset.csv', output_dir=SEARCH_DIR, *, random_state=42):
    """Publish a complete search and candidate directory or nothing."""
    source = ingest_training_data(data_path)
    config, report = search(source, random_state=random_state)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    destination = output_dir / f'{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}'
    staging = Path(mkdtemp(prefix='.search-', dir=output_dir))
    try:
        candidate = run_training_snapshot(source, staging / 'candidate', config)
        report['candidate_path'] = candidate.relative_to(staging).as_posix()
        report['candidate_manifest_sha256'] = hashlib.sha256((candidate / 'manifest.json').read_bytes()).hexdigest()
        report['promoted'] = False
        report['candidate_validation_role'] = 'threshold_calibration_and_descriptive_metrics'
        rows = []
        for trial in report['trials']:
            row = {k: v for k, v in trial.items() if k not in ('parameters', 'folds')}
            row['parameters'] = json.dumps(trial['parameters'], sort_keys=True)
            for i, scores in enumerate(trial['folds'], 1):
                row.update({f'fold_{i}_{key}': value for key, value in scores.items()})
            rows.append(row)
        pd.DataFrame(rows).to_csv(staging / 'search_trials.csv', index=False)
        report['trials_csv_sha256'] = hashlib.sha256((staging / 'search_trials.csv').read_bytes()).hexdigest()
        (staging / 'search_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    log.info('Search complete: %s (active model unchanged)', destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_DIR / 'cloud_dataset.csv')
    parser.add_argument('--output-dir', type=Path, default=SEARCH_DIR)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument("--track-mlflow", action="store_true", help="Import the completed run into MLflow")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        result = run_search(args.data, args.output_dir, random_state=args.random_state)
    except Exception as exc:
        log.error('Hyperparameter search failed: %s', exc)
        return 1
    print(result)
    if args.track_mlflow:
        from pipelines.experiment_tracking import track_or_report
        try:
            track_or_report(result)
        except Exception as exc:
            log.error("MLflow import failed: %s", exc)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
