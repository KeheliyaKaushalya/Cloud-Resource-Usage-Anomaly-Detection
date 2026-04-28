from prometheus_client import Counter, Histogram, Gauge, start_http_server
import time

# Metrics
prediction_counter = Counter('predictions_total', 'Total predictions made')
anomaly_counter = Counter('anomalies_detected', 'Total anomalies detected')
prediction_latency = Histogram('prediction_latency_seconds', 'Prediction latency')
model_confidence = Gauge('model_confidence', 'Model confidence score')
api_errors = Counter('api_errors_total', 'Total API errors')

def record_prediction(prediction, probability, latency):
    """Record prediction metrics"""
    prediction_counter.inc()
    
    if prediction == 1:
        anomaly_counter.inc()
    
    prediction_latency.observe(latency)
    model_confidence.set(probability)

if __name__ == '__main__':
    # Start Prometheus metrics server
    start_http_server(9090)
    print("Metrics server started on port 9090")
    
    while True:
        time.sleep(1)