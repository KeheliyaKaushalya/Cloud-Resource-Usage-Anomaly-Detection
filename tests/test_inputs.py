"""Exercise production request validation via the HTTP boundary."""
import pytest


@pytest.mark.parametrize("field", ["CPU_Usage", "Memory_Usage"])
@pytest.mark.parametrize("value", [-0.1, 100.1, None, "not-a-number"])
def test_invalid_percentage(client, fake_model, metrics, field, value):
    metrics[field] = value
    response = client.post("/predict", json=metrics)
    assert response.status_code == 422, response.text
    assert any(error["loc"] == ["body", field] for error in response.json()["detail"])
    assert fake_model.inputs == []


@pytest.mark.parametrize("value", [0, 100])
def test_percentage_boundaries(client, metrics, value):
    metrics.update(CPU_Usage=value, Memory_Usage=value)
    response = client.post("/predict", json=metrics)
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("field", ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO",
                                    "Workload_Type", "User_ID", "timestamp"])
def test_required_field(client, fake_model, metrics, field):
    del metrics[field]
    response = client.post("/predict", json=metrics)
    assert response.status_code == 422
    assert any(error["loc"] == ["body", field] and error["type"] == "missing"
               for error in response.json()["detail"])
    assert fake_model.inputs == []


@pytest.mark.parametrize("workload", ["Web_Service", "Database_Query", "Video_Streaming", "Crypto_Mining", "Backup"])
def test_currently_supported_workload_types(client, metrics, workload):
    # Categories learned from the training partition.
    metrics["Workload_Type"] = workload
    assert client.post("/predict", json=metrics).status_code == 200


def test_unknown_workload(client, fake_model, metrics):
    metrics["Workload_Type"] = "Unknown"
    response = client.post("/predict", json=metrics)
    assert response.status_code == 422
    assert any(error["loc"] == ["body", "Workload_Type"] for error in response.json()["detail"])
    assert fake_model.inputs == []


def test_invalid_batch_member(client, fake_model, metrics):
    invalid = dict(metrics, Memory_Usage=None)
    response = client.post("/predict/batch", json={"metrics": [metrics, invalid]})
    assert response.status_code == 422
    assert any(error["loc"] == ["body", "metrics", 1, "Memory_Usage"]
               for error in response.json()["detail"])
    assert fake_model.inputs == []


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Known defect: timestamp strings are parsed after request validation")
def test_invalid_timestamp_is_client_error(client, metrics):
    metrics["timestamp"] = "not-a-timestamp"
    assert client.post("/predict", json=metrics).status_code == 422


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Known defect: empty batches are accepted by the request schema")
def test_empty_batch_is_client_error(client):
    assert client.post("/predict/batch", json={"metrics": []}).status_code == 422
