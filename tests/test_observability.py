"""Exercise real HTTP instrumentation and the scrape contract."""
import json
import os
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
import pytest

from backend.api import create_app
from backend import observability
from backend.prediction_repository import PredictionRepository


def scrape(client):
    response = client.get('/metrics')
    assert response.status_code == 200
    assert response.headers['content-type'].startswith('text/plain')
    return {(s.name, tuple(sorted(s.labels.items()))): s.value
            for f in text_string_to_metric_families(response.text) for s in f.samples}


def sample(values, name, **labels):
    return values[(name, tuple(sorted(labels.items())))]


def test_scrapes_excluded_and_registries_isolated(client, prediction_service):
    client.get('/health')
    first = scrape(client)
    second = scrape(client)
    assert sample(first, 'cloud_http_requests_total', method='GET', route='/health', status='200') == 1
    assert first == second
    assert sample(second, 'cloud_http_in_progress') == 0
    with TestClient(create_app(service_factory=lambda: prediction_service)) as other:
        assert not any(name == 'cloud_http_requests_total' for name, _ in scrape(other))


def test_committed_single_and_batch(client, metrics):
    response = client.post('/predict', json=metrics)
    assert response.status_code == 200
    batch = client.post('/predict/batch', json={'metrics': [metrics, dict(metrics, CPU_Usage=20, timestamp='2026-04-27T10:31:00')]})
    assert batch.status_code == 200
    values = scrape(client)
    for mode, total, anomalies in [('single',1,response.json()['prediction']), ('batch',2,batch.json()['anomalies_detected'])]:
        assert sample(values, 'cloud_predictions_total', mode=mode, result='anomaly') == anomalies
        assert sample(values, 'cloud_predictions_total', mode=mode, result='normal') == total-anomalies
        for op in ('inference','persistence'):
            assert sample(values, 'cloud_prediction_operation_duration_seconds_count', mode=mode, operation=op, outcome='success') == 1
    assert sample(values, 'cloud_http_request_duration_seconds_count', method='POST', route='/predict/batch') == 1


def test_validation_and_route_cardinality(client, metrics):
    assert client.post('/predict', json=dict(metrics, CPU_Usage=-1)).status_code == 422
    for path in ('/private-user-123', '/private-user-456'):
        assert client.get(path).status_code == 404
    for row in (123,456):
        assert client.get(f'/predictions/{row}').status_code == 404
    values = scrape(client)
    assert sample(values,'cloud_http_requests_total',method='POST',route='/predict',status='422')==1
    assert sample(values,'cloud_http_requests_total',method='GET',route='unmatched',status='404')==2
    assert sample(values,'cloud_http_requests_total',method='GET',route='/predictions/{prediction_id}',status='404')==2
    assert sample(values,'cloud_predictions_total',mode='single',result='anomaly')==0
    assert 'private-user' not in client.get('/metrics').text
    assert metrics['User_ID'] not in client.get('/metrics').text


@pytest.mark.parametrize('batch',[False,True])
@pytest.mark.parametrize('operation',['inference','persistence'])
def test_failure_not_committed(client,metrics,prediction_service,monkeypatch,batch,operation):
    def fail(*a,**kw):
        raise RuntimeError('private exception message')
    mode='batch' if batch else 'single'
    if operation=='inference':
        monkeypatch.setattr(prediction_service,'predict_batch' if batch else 'predict',fail)
    else:
        monkeypatch.setattr(PredictionRepository,'save_request',fail)
    route='/predict/batch' if batch else '/predict'
    assert client.post(route,json={'metrics':[metrics]} if batch else metrics).status_code==500
    values=scrape(client)
    assert sample(values,'cloud_prediction_operation_failures_total',mode=mode,operation=operation)==1
    assert sample(values,'cloud_prediction_operation_duration_seconds_count',mode=mode,operation=operation,outcome='error')==1
    assert sample(values,'cloud_http_requests_total',method='POST',route=route,status='500')==1
    for result in ('normal','anomaly'):
        assert sample(values,'cloud_predictions_total',mode=mode,result=result)==0
    assert 'private exception message' not in client.get('/metrics').text
    assert client.get('/predictions').json()['items']==[]


def write_report(root,status='high',version='a'*64,**updates):
    report=dict(schema_version=1,model_name='Random Forest',bundle_sha256=version,status=status,current_rows=122,window={'end_exclusive':'2026-12-15T07:29:14Z'})
    report.update(updates)
    path=root/'20261215T072914-00000000000000000000000000000000.json'
    path.write_text(json.dumps(report),encoding='utf-8')
    return path


@pytest.mark.parametrize('status',observability.STATUSES)
def test_drift_status_and_freshness(tmp_path,monkeypatch,prediction_service,status):
    monkeypatch.setattr(observability,'REPORT_DIR',tmp_path)
    prediction_service.bundle_sha256='a'*64
    with TestClient(create_app(service_factory=lambda: prediction_service)) as client:
        assert sample(scrape(client),'cloud_drift_report_available')==0
        write_report(tmp_path,status=status)
        values=scrape(client)
        assert sample(values,'cloud_drift_report_available')==1
        assert sample(values,'cloud_drift_sample_rows')==122
        assert sample(values,'cloud_drift_report_timestamp_seconds')==datetime(2026,12,15,7,29,14,tzinfo=timezone.utc).timestamp()
        for label in observability.STATUSES:
            assert sample(values,'cloud_drift_status',status=label)==int(label==status)
        assert 'a'*64 not in client.get('/metrics').text


@pytest.mark.parametrize('kind',['mismatch','malformed','invalid_status','invalid_rows','naive_time','oversized'])
def test_invalid_report_unavailable(tmp_path,kind):
    collector=observability.DriftCollector(lambda:'a'*64,tmp_path)
    path=write_report(tmp_path,version='b'*64 if kind=='mismatch' else 'a'*64,status='nonsense' if kind=='invalid_status' else 'high',current_rows=-1 if kind=='invalid_rows' else 122,window={'end_exclusive':'2026-12-15T07:29:14' if kind=='naive_time' else '2026-12-15T07:29:14Z'})
    if kind=='malformed': path.write_text('{broken')
    if kind=='oversized': path.write_bytes(b'x'*(1024*1024+1))
    assert collector.snapshot() is None
    metrics=list(collector.collect())
    assert len(metrics)==1 and metrics[0].samples[0].value==0


def test_newest_mismatch_no_stale_fallback(tmp_path):
    old=write_report(tmp_path)
    os.utime(old,(1,1))
    old.rename(tmp_path/'20261215T072913-00000000000000000000000000000000.json')
    write_report(tmp_path,version='b'*64)
    assert observability.DriftCollector(lambda:'a'*64,tmp_path).snapshot() is None
