import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "DataSentry Unified Engine"


def test_api_profile_upload():
    with open("data/sample.csv", "rb") as f:
        response = client.post(
            "/api/profile",
            files={"file": ("sample.csv", f, "text/csv")},
        )

    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "quality_score" in data
    assert data["summary"]["row_count"] == 20


def test_api_profile_constant_column():
    response = client.post(
        "/api/profile",
        files={"file": ("constant.csv", b"value\n5\n5\n5\n", "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["columns"]["value"]["skewness"] is None


def test_api_validate_accepts_array_of_rules():
    rules = [{"type": "required_columns", "columns": ["id"]}]
    with open("data/sample.csv", "rb") as f:
        response = client.post(
            "/api/validate",
            files={"file": ("sample.csv", f, "text/csv")},
            data={"rules_json": json.dumps(rules)},
        )

    assert response.status_code == 200
    assert response.json()["total_rules"] == 1


def test_api_validate_accepts_object_with_rules():
    rules = {"rules": [{"type": "required_columns", "columns": ["id"]}]}
    with open("data/sample.csv", "rb") as f:
        response = client.post(
            "/api/validate",
            files={"file": ("sample.csv", f, "text/csv")},
            data={"rules_json": json.dumps(rules)},
        )

    assert response.status_code == 200
    assert response.json()["total_rules"] == 1


def test_api_validate_rejects_scalar_rules_json():
    with open("data/sample.csv", "rb") as f:
        response = client.post(
            "/api/validate",
            files={"file": ("sample.csv", f, "text/csv")},
            data={"rules_json": "5"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Rules JSON must be a JSON array or object."


@pytest.mark.parametrize(
    "rules",
    [
        "{",
        '{"rules":"bad"}',
        '{"rules":null}',
        '{}',
        '[5]',
        '[{}]',
        '[{"type":"range"}]',
        '[{"type":"range","column":"age","min":"0"}]',
        '[{"type":"required_columns","columns":"id"}]',
        '[{"type":"allowed_values","column":"id","values":[{}]}]',
    ],
)
def test_api_validate_rejects_invalid_rule_structures(rules):
    response = client.post(
        "/api/validate",
        files={"file": ("sample.csv", b"age\n25\n30\n150\n", "text/csv")},
        data={"rules_json": rules},
    )
    assert response.status_code == 400
    assert response.json()["detail"]


@pytest.mark.parametrize("wrapped", [False, True])
def test_api_validate_range_regression(wrapped):
    rules = [{"type": "range", "column": "age", "min": 0, "max": 120}]
    response = client.post(
        "/api/validate",
        files={"file": ("sample.csv", b"age\n25\n30\n150\n", "text/csv")},
        data={"rules_json": json.dumps({"rules": rules} if wrapped else rules)},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["failed_rules"] == 1
    assert result["results"][0]["sample_violating_values"] == [150]


def test_api_anomalies_upload():
    with open("data/sample.csv", "rb") as f:
        response = client.post(
            "/api/anomalies",
            files={"file": ("sample.csv", f, "text/csv")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "IsolationForest"
    assert data["total_anomalies"] >= 1


def test_api_anomalies_upload_lof():
    with open("data/sample.csv", "rb") as f:
        response = client.post(
            "/api/anomalies",
            files={"file": ("sample.csv", f, "text/csv")},
            data={"algorithm": "lof"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "LOF"
    assert data["total_anomalies"] >= 1


def test_api_anomalies_upload_zscore_and_modified_zscore():
    csv = b"id,metric\n1,10\n2,11\n3,10\n4,11\n5,10\n6,11\n7,10\n8,500\n"
    for alg, expected_name in (("zscore", "ZScore"), ("modified_zscore", "ModifiedZScore")):
        response = client.post(
            "/api/anomalies",
            files={"file": ("stats.csv", csv, "text/csv")},
            data={"algorithm": alg, "threshold": "2.0"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["algorithm"] == expected_name
        assert [a["row_index"] for a in data["anomalies"]] == [7]

    bad_resp = client.post(
        "/api/anomalies",
        files={"file": ("stats.csv", csv, "text/csv")},
        data={"algorithm": "zscore", "threshold": "0"},
    )
    assert bad_resp.status_code == 422


@pytest.fixture
def drift_files():
    return {
        "reference_file": ("reference.csv", b"price\n1\n2\n3\n4\n", "text/csv"),
        "current_file": ("current.csv", b"price\n5\n6\n7\n8\n", "text/csv"),
    }


@pytest.mark.parametrize(
    "form, alpha, drifted",
    [({}, 0.05, True), ({"alpha": "0.01"}, 0.01, False)],
)
def test_api_drift_upload(drift_files, form, alpha, drifted):
    # The two-sample KS p-value for these samples is about 0.029.
    response = client.post("/api/drift", files=drift_files, data=form)

    assert response.status_code == 200
    result = response.json()
    assert result["alpha"] == alpha
    assert result["columns"]["price"]["reference_mean"] == 2.5
    assert result["columns"]["price"]["current_mean"] == 6.5
    assert result["summary"]["drift_detected"] is drifted


def test_api_drift_tests_category_columns():
    response = client.post(
        "/api/drift",
        files={
            "reference_file": ("reference.csv", b"plan\n" + b"free\n" * 50, "text/csv"),
            "current_file": ("current.csv", b"plan\n" + b"pro\n" * 50, "text/csv"),
        },
    )

    assert response.status_code == 200
    plan = response.json()["columns"]["plan"]
    assert plan["test"] == "chi_square"
    assert plan["drift"] is True
    assert plan["new_categories"] == ["pro"]


@pytest.mark.parametrize("alpha", ["0", "1", "nan"])
def test_api_drift_rejects_invalid_alpha(drift_files, alpha):
    response = client.post("/api/drift", files=drift_files, data={"alpha": alpha})

    assert response.status_code == 422
    assert "alpha" in response.json()["detail"]


@pytest.mark.parametrize("field", ["reference_file", "current_file"])
def test_api_drift_rejects_malformed_csv(drift_files, field):
    drift_files[field] = ("empty.csv", b"", "text/csv")
    response = client.post("/api/drift", files=drift_files)

    assert response.status_code == 400
    assert "Failed to parse CSV" in response.json()["detail"]


@pytest.mark.parametrize("field", ["reference_file", "current_file"])
def test_api_drift_rejects_malformed_parquet(drift_parquet_files, field):
    reference, current = drift_parquet_files
    files = {
        "reference_file": ("reference.parquet", reference, "application/octet-stream"),
        "current_file": ("current.pq", current, "application/octet-stream"),
    }
    files[field] = ("broken.parquet", b"this is not a parquet file", "application/octet-stream")
    response = client.post("/api/drift", files=files)

    assert response.status_code == 400
    assert "Failed to parse Parquet" in response.json()["detail"]


def test_api_drift_rejects_nonfinite_result(drift_files):
    drift_files["current_file"] = ("current.csv", b"price\n5\ninf\n", "text/csv")
    response = client.post("/api/drift", files=drift_files)

    assert response.status_code == 422
    assert "finite" in response.json()["detail"]


def test_html_report_escapes_column_names():
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    csv = b"<img src=x onerror=alert(1)>\n1\n2\n3\n"

    response = client.post(
        "/api/report/html",
        files={"file": ("test.csv", csv, "text/csv")},
    )

    assert response.status_code == 200
    assert "<img src=x" not in response.text
    assert "&lt;img src=x" in response.text


def test_api_profile_and_report_handle_infinite_values():
    csv = b"mixed,all_inf\n1.0,inf\n2.0,-inf\ninf,inf\n-inf,-inf\n"

    profile_response = client.post(
        "/api/profile",
        files={"file": ("inf.csv", csv, "text/csv")},
    )
    assert profile_response.status_code == 200
    data = profile_response.json()

    mixed = data["columns"]["mixed"]
    assert mixed["min"] == 1.0
    assert mixed["max"] == 2.0
    assert mixed["mean"] == 1.5
    assert sum(bucket["count"] for bucket in mixed["distribution"]) == 2

    all_inf = data["columns"]["all_inf"]
    assert "min" not in all_inf
    assert "distribution" not in all_inf
    assert data["sample_data"][0]["all_inf"] is None
    assert data["sample_data"][2]["mixed"] is None

    report_response = client.post(
        "/api/report/html",
        files={"file": ("inf.csv", csv, "text/csv")},
    )
    assert report_response.status_code == 200
    assert "mixed" in report_response.text
    assert "all_inf" in report_response.text


def _to_parquet_bytes(df):
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def sample_parquet_bytes():
    return _to_parquet_bytes(pd.read_csv("data/sample.csv"))


@pytest.fixture(scope="module")
def stats_parquet_bytes():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8],
            "metric": [10, 11, 10, 11, 10, 11, 10, 500],
        }
    )
    return _to_parquet_bytes(df)


@pytest.fixture(scope="module")
def age_parquet_bytes():
    return _to_parquet_bytes(pd.DataFrame({"age": [25, 30, 150]}))


@pytest.fixture(scope="module")
def drift_parquet_files():
    reference = _to_parquet_bytes(pd.DataFrame({"price": [1, 2, 3, 4]}))
    current = _to_parquet_bytes(pd.DataFrame({"price": [5, 6, 7, 8]}))
    return reference, current


@pytest.mark.parametrize("filename", ["sample.parquet", "sample.pq", "sample.PARQUET"])
def test_api_profile_upload_parquet(sample_parquet_bytes, filename):
    response = client.post(
        "/api/profile",
        files={"file": (filename, sample_parquet_bytes, "application/octet-stream")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["summary"]["row_count"] == 20
    assert "quality_score" in data
    assert "columns" in data


def test_api_profile_parquet_matches_csv(sample_parquet_bytes):
    with open("data/sample.csv", "rb") as f:
        csv_content = f.read()
    csv_response = client.post(
        "/api/profile",
        files={"file": ("sample.csv", csv_content, "text/csv")},
    )
    parquet_response = client.post(
        "/api/profile",
        files={"file": ("sample.parquet", sample_parquet_bytes, "application/octet-stream")},
    )

    assert csv_response.status_code == 200
    assert parquet_response.status_code == 200
    csv_data = csv_response.json()
    parquet_data = parquet_response.json()
    assert parquet_data["summary"] == csv_data["summary"]
    assert parquet_data["quality_score"] == csv_data["quality_score"]
    assert list(parquet_data["columns"]) == list(csv_data["columns"])


def test_api_validate_parquet(age_parquet_bytes):
    rules = [{"type": "range", "column": "age", "min": 0, "max": 120}]
    response = client.post(
        "/api/validate",
        files={"file": ("age.parquet", age_parquet_bytes, "application/octet-stream")},
        data={"rules_json": json.dumps(rules)},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["total_rules"] == 1
    assert result["failed_rules"] == 1
    assert result["results"][0]["sample_violating_values"] == [150]


def test_api_anomalies_upload_parquet(sample_parquet_bytes):
    response = client.post(
        "/api/anomalies",
        files={"file": ("sample.pq", sample_parquet_bytes, "application/octet-stream")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "IsolationForest"
    assert data["total_anomalies"] >= 1


def test_api_anomalies_upload_parquet_zscore(stats_parquet_bytes):
    response = client.post(
        "/api/anomalies",
        files={"file": ("stats.parquet", stats_parquet_bytes, "application/octet-stream")},
        data={"algorithm": "zscore", "threshold": "2.0"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "ZScore"
    assert [a["row_index"] for a in data["anomalies"]] == [7]


def test_api_drift_upload_parquet(drift_parquet_files):
    reference, current = drift_parquet_files
    response = client.post(
        "/api/drift",
        files={
            "reference_file": ("reference.parquet", reference, "application/octet-stream"),
            "current_file": ("current.pq", current, "application/octet-stream"),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["columns"]["price"]["reference_mean"] == 2.5
    assert result["columns"]["price"]["current_mean"] == 6.5
    assert result["summary"]["drift_detected"] is True


def test_api_drift_mixed_csv_and_parquet(drift_parquet_files):
    reference, _ = drift_parquet_files
    response = client.post(
        "/api/drift",
        files={
            "reference_file": ("reference.parquet", reference, "application/octet-stream"),
            "current_file": ("current.csv", b"price\n5\n6\n7\n8\n", "text/csv"),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["columns"]["price"]["reference_mean"] == 2.5
    assert result["columns"]["price"]["current_mean"] == 6.5
    assert result["summary"]["drift_detected"] is True


def test_api_report_html_parquet(sample_parquet_bytes):
    response = client.post(
        "/api/report/html",
        files={"file": ("sample.parquet", sample_parquet_bytes, "application/octet-stream")},
    )

    assert response.status_code == 200
    assert "DataSentry Quality Report" in response.text
    assert "Total Rows" in response.text


@pytest.mark.parametrize(
    "endpoint, fields",
    [
        ("/api/profile", {"file": "file"}),
        ("/api/validate", {"file": "file"}),
        ("/api/anomalies", {"file": "file"}),
        ("/api/report/html", {"file": "file"}),
        ("/api/drift", {"reference_file": "reference_file", "current_file": "current_file"}),
    ],
)
def test_api_rejects_unsupported_extension(endpoint, fields):
    files = {
        field: (f"{name}.txt", b"a\n1\n2\n", "text/plain")
        for name, field in fields.items()
    }
    response = client.post(endpoint, files=files)

    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_api_profile_rejects_missing_extension():
    response = client.post(
        "/api/profile",
        files={"file": ("sample", b"a\n1\n2\n", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


@pytest.mark.parametrize("field", ["reference_file", "current_file"])
def test_api_drift_rejects_unsupported_extension(drift_files, field):
    drift_files[field] = ("bad.txt", b"price\n1\n2\n", "text/plain")
    response = client.post("/api/drift", files=drift_files)

    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


@pytest.mark.parametrize(
    "endpoint, fields",
    [
        ("/api/profile", {"file": "file"}),
        ("/api/validate", {"file": "file"}),
        ("/api/anomalies", {"file": "file"}),
        ("/api/report/html", {"file": "file"}),
        ("/api/drift", {"reference_file": "reference_file", "current_file": "current_file"}),
    ],
)
@pytest.mark.parametrize("filename", ["broken.parquet", "broken.pq"])
def test_api_rejects_malformed_parquet(endpoint, fields, filename):
    files = {
        field: (filename, b"this is not a parquet file", "application/octet-stream")
        for name, field in fields.items()
    }
    response = client.post(endpoint, files=files)

    assert response.status_code == 400
    assert "Failed to parse Parquet" in response.json()["detail"]


@pytest.mark.parametrize(
    "endpoint, fields",
    [
        ("/api/profile", {"file": "file"}),
        ("/api/validate", {"file": "file"}),
        ("/api/anomalies", {"file": "file"}),
        ("/api/report/html", {"file": "file"}),
        ("/api/drift", {"reference_file": "reference_file", "current_file": "current_file"}),
    ],
)
def test_api_rejects_malformed_csv(endpoint, fields):
    files = {
        field: (f"{name}.csv", b"", "text/csv")
        for name, field in fields.items()
    }
    response = client.post(endpoint, files=files)

    assert response.status_code == 400
    assert "Failed to parse CSV" in response.json()["detail"]
