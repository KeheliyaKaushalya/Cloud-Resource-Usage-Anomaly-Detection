from fastapi.testclient import TestClient
from backend.api import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_single_prediction():
    test_data = {
        "CPU_Usage": 85.5,
        "Memory_Usage": 70.2,
        "Disk_IO": 150.3,
        "Network_IO": 90.1,
        "Workload_Type": "Batch",
        "User_ID": "user_test",
        "timestamp": "2026-04-27T10:30:00"
    }
    
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    
    result = response.json()
    assert "prediction" in result
    assert "anomaly_probability" in result
    assert result["prediction"] in [0, 1]
    assert 0 <= result["anomaly_probability"] <= 1

def test_batch_prediction():
    test_batch = {
        "metrics": [
            {
                "CPU_Usage": 85.5,
                "Memory_Usage": 70.2,
                "Disk_IO": 150.3,
                "Network_IO": 90.1,
                "Workload_Type": "Batch",
                "User_ID": "user_001",
                "timestamp": "2026-04-27T10:30:00"
            },
            {
                "CPU_Usage": 45.2,
                "Memory_Usage": 55.8,
                "Disk_IO": 100.5,
                "Network_IO": 70.3,
                "Workload_Type": "Interactive",
                "User_ID": "user_002",
                "timestamp": "2026-04-27T10:35:00"
            }
        ]
    }
    
    response = client.post("/predict/batch", json=test_batch)
    assert response.status_code == 200
    
    result = response.json()
    assert result["total"] == 2
    assert "results" in result
    assert len(result["results"]) == 2

def test_invalid_input():
    invalid_data = {
        "CPU_Usage": 150,  # Invalid range
        "Memory_Usage": 70.2,
        "Disk_IO": 150.3,
        "Network_IO": 90.1,
        "Workload_Type": "Unknown",
        "User_ID": "user_test",
        "timestamp": "2026-04-27T10:30:00"
    }
    
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 500 or response.status_code == 422