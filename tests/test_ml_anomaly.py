
import json
import math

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


def test_zscore_anomaly_detector(sample_data):
    iso_result = MLAnomalyDetector(sample_data, contamination=0.1).detect_anomalies()
    detector = MLAnomalyDetector(sample_data, algorithm="zscore")
    result = detector.detect_anomalies()

    assert set(result.keys()) == set(iso_result.keys())
    assert result["algorithm"] == "ZScore"
    assert result["evaluated_rows"] == len(sample_data)
    assert result["features_used"] == ["age", "salary"]
    assert [a["row_index"] for a in result["anomalies"]] == [20]
    top = result["anomalies"][0]
    assert top["suspected_primary_feature"] == "salary"
    assert top["feature_z_score"] > 3.0
    assert 0.0 <= top["anomaly_score"] <= 1.0


def test_modified_zscore_anomaly_detector(sample_data):
    iso_result = MLAnomalyDetector(sample_data, contamination=0.1).detect_anomalies()
    detector = MLAnomalyDetector(sample_data, algorithm="modified_zscore")
    result = detector.detect_anomalies()

    assert set(result.keys()) == set(iso_result.keys())
    assert result["algorithm"] == "ModifiedZScore"
    assert result["evaluated_rows"] == len(sample_data)
    assert result["features_used"] == ["age", "salary"]
    assert [a["row_index"] for a in result["anomalies"]] == [20]
    top = result["anomalies"][0]
    assert top["suspected_primary_feature"] == "salary"
    assert top["feature_z_score"] > 3.5
    assert 0.0 <= top["anomaly_score"] <= 1.0


def test_zscore_configurable_threshold():
    # Mild outlier has |z| ~= 2.68: missed at default 3.0, caught at threshold=2.0
    df = pd.DataFrame({"value": [10.0] * 8 + [25.0]})
    strict = MLAnomalyDetector(df, algorithm="zscore").detect_anomalies()
    sensitive = MLAnomalyDetector(
        df, algorithm="zscore", threshold=2.0
    ).detect_anomalies()

    assert strict["total_anomalies"] == 0
    assert [a["row_index"] for a in sensitive["anomalies"]] == [8]


def test_zero_std_and_zero_mad_do_not_produce_nan():
    constant_df = pd.DataFrame({"a": [5.0] * 6, "b": [10] * 6})
    for alg in ("zscore", "modified_zscore"):
        res = MLAnomalyDetector(constant_df, algorithm=alg).detect_anomalies()
        assert res["total_anomalies"] == 0
        assert res["anomalies"] == []

    # Majority identical (>50% same) => MAD is 0, while row 8 is still an outlier
    zero_mad_df = pd.DataFrame({
        "const_col": [1.0] * 9,
        "skewed": [10.0] * 8 + [1000.0],
    })
    mad_res = MLAnomalyDetector(
        zero_mad_df, algorithm="modified_zscore"
    ).detect_anomalies()
    assert [a["row_index"] for a in mad_res["anomalies"]] == [8]
    top = mad_res["anomalies"][0]
    assert top["suspected_primary_feature"] == "skewed"
    assert pd.notna(top["anomaly_score"])
    assert pd.notna(top["feature_z_score"])


def test_invalid_threshold(sample_data):
    for bad in (0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="threshold"):
            MLAnomalyDetector(
                sample_data,
                algorithm="zscore",
                threshold=bad,
            )


def test_statistical_detectors_handle_nullable_integers():
    df = pd.DataFrame({
        "metric": pd.Series([10, 11, pd.NA, 10, 11, 10, 11, 500], dtype="Int64"),
    })
    for alg, expected_name in (("zscore", "ZScore"), ("modified_zscore", "ModifiedZScore")):
        res = MLAnomalyDetector(
            df, algorithm=alg, threshold=2.0
        ).detect_anomalies()
        assert res["algorithm"] == expected_name
        assert [a["row_index"] for a in res["anomalies"]] == [7]


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "algorithm", ["isolation_forest", "lof", "zscore", "modified_zscore"]
)
def test_infinite_values_do_not_hide_outliers(algorithm, bad_value):
    values = [30.0 + i % 3 for i in range(20)] + [500.0, bad_value]
    df = pd.DataFrame({"value": values})

    result = MLAnomalyDetector(df, algorithm=algorithm).detect_anomalies()

    assert result["anomalies"]
    top = result["anomalies"][0]
    assert top["row_index"] == 20
    assert top["anomaly_score"] == 1.0
    for anomaly in result["anomalies"]:
        assert math.isfinite(anomaly["anomaly_score"])
        assert math.isfinite(anomaly["feature_z_score"])


def test_infinite_value_is_returned_as_null():
    # Row 20 is an outlier in "amount" and also holds inf in "ratio"
    df = pd.DataFrame({
        "amount": [10.0, 11.0] * 10 + [500.0],
        "ratio": [1.0, 2.0] * 10 + [float("inf")],
    })

    result = MLAnomalyDetector(df, algorithm="zscore").detect_anomalies()

    assert [a["row_index"] for a in result["anomalies"]] == [20]
    assert result["anomalies"][0]["data"] == {"amount": 500.0, "ratio": None}
    # The API sends this result as JSON, which cannot hold inf or NaN
    json.dumps(result, allow_nan=False)
