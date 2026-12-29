import json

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