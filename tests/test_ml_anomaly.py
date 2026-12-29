
import pytest
import pandas as pd

from datasentry.core.ml_anomaly import MLAnomalyDetector


@pytest.fixture
def sample_data():
    # 20 regular points + 1 massive outlier
    return pd.DataFrame({
        "age": [
            25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
            35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 18
        ],
        "salary": [
            50000, 52000, 51000, 53000, 55000, 54000,
            56000, 58000, 57000, 59000, 60000, 62000,
            61000, 63000, 65000, 64000, 66000, 68000,
            67000, 69000, 2500000
        ],
    })


def test_ml_anomaly_detector(sample_data):
    # Isolation Forest should remain the default algorithm
    detector = MLAnomalyDetector(sample_data, contamination=0.1)
    result = detector.detect_anomalies()

    assert result["algorithm"] == "IsolationForest"
    assert result["total_anomalies"] > 0

    # The extreme row should be detected as an anomaly
    top_anomaly = result["anomalies"][0]
    assert top_anomaly["row_index"] == 20
    assert top_anomaly["anomaly_score"] > 0.5


def test_lof_anomaly_detector(sample_data):
    # LOF should work as an alternative algorithm
    detector = MLAnomalyDetector(
        sample_data,
        contamination=0.1,
        algorithm="lof",
    )
    result = detector.detect_anomalies()

    assert result["algorithm"] == "LOF"
    assert result["evaluated_rows"] == len(sample_data)
    assert result["features_used"] == ["age", "salary"]
    assert result["total_anomalies"] > 0
    assert 0 <= result["anomaly_percentage"] <= 100

    for anomaly in result["anomalies"]:
        assert "row_index" in anomaly
        assert "anomaly_score" in anomaly
        assert "suspected_primary_feature" in anomaly
        assert "feature_z_score" in anomaly
        assert "data" in anomaly


def test_lof_detects_isolated_outlier():
    df = pd.DataFrame({
        "x": [0.0, 0.1, 0.0, 0.1, 10.0],
        "y": [0.0, 0.0, 0.1, 0.1, 10.0],
    })

    detector = MLAnomalyDetector(
        df,
        contamination=0.2,
        algorithm="lof",
        n_neighbors=2,
    )

    result = detector.detect_anomalies()

    anomaly_indices = [
        anomaly["row_index"]
        for anomaly in result["anomalies"]
    ]

    assert 4 in anomaly_indices


def test_invalid_algorithm(sample_data):
    # Invalid algorithms should be rejected during initialization
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        MLAnomalyDetector(
            sample_data,
            algorithm="invalid",
        )


def test_lof_small_dataset():
    # LOF requires at least 3 rows in this implementation
    df = pd.DataFrame({
        "value": [10, 20],
    })

    detector = MLAnomalyDetector(
        df,
        algorithm="lof",
    )
    result = detector.detect_anomalies()

    assert "error" in result
    assert "at least 3 rows" in result["error"]
    assert result["total_anomalies"] == 0


def test_invalid_contamination(sample_data):
    with pytest.raises(ValueError, match="Contamination"):
        MLAnomalyDetector(
            sample_data,
            contamination=0,
        )


def test_contamination_above_limit(sample_data):
    with pytest.raises(ValueError, match="Contamination"):
        MLAnomalyDetector(
            sample_data,
            contamination=0.8,
        )


def test_invalid_n_neighbors(sample_data):
    with pytest.raises(ValueError, match="n_neighbors"):
        MLAnomalyDetector(
            sample_data,
            algorithm="lof",
            n_neighbors=0,
        )


def test_anomaly_preserves_large_integer_id(sample_data):
    sample_data["salary"] = sample_data["salary"].astype(float)
    sample_data["id"] = [2**53 + 1 + 2 * i for i in range(len(sample_data))]
    result = MLAnomalyDetector(sample_data, contamination=0.1).detect_anomalies(
        feature_columns=["salary"]
    )

    assert result["anomalies"]
    for anomaly in result["anomalies"]:
        identifier = anomaly["data"]["id"]
        assert isinstance(identifier, int)
        assert identifier == sample_data["id"].iat[anomaly["row_index"]]
