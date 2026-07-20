"""
Prometheus Metrics Exporter for Real-Time Prediction API & Platform Telemetry.
Emits counters, gauges, and latency histograms for Prometheus & Grafana ingestion.
"""

try:
    from prometheus_client import Counter, Histogram, Gauge
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False


if PROMETHEUS_AVAILABLE:
    # 1. Total Requests Counter
    PREDICTION_REQUESTS_TOTAL = Counter(
        "prediction_requests_total",
        "Total number of inference prediction requests",
        ["endpoint", "status"],
    )

    # 2. Fraud Detections Counter
    FRAUD_DETECTIONS_TOTAL = Counter(
        "fraud_detections_total",
        "Total number of positive fraud predictions detected",
    )

    # 3. Latency Histogram
    PREDICTION_LATENCY_SECONDS = Histogram(
        "prediction_latency_seconds",
        "Inference request processing latency in seconds",
        ["endpoint"],
    )

    # 4. Feature Drift Share Gauge
    FEATURE_DRIFT_SHARE_GAUGE = Gauge(
        "feature_drift_share",
        "Current ratio of drifted features (0.0 - 1.0)",
    )


def record_prediction(endpoint: str, status_code: int, duration_sec: float, is_fraud: bool = False) -> None:
    """Records prediction telemetry metrics in Prometheus registries."""
    if PROMETHEUS_AVAILABLE:
        PREDICTION_REQUESTS_TOTAL.labels(endpoint=endpoint, status=str(status_code)).inc()
        PREDICTION_LATENCY_SECONDS.labels(endpoint=endpoint).observe(duration_sec)
        if is_fraud:
            FRAUD_DETECTIONS_TOTAL.inc()


def record_drift_share(share: float) -> None:
    """Updates feature drift share gauge in Prometheus."""
    if PROMETHEUS_AVAILABLE:
        FEATURE_DRIFT_SHARE_GAUGE.set(share)
