import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from datasentry.cli import app

runner = CliRunner()


def read_json(path):
    def reject(constant):
        raise ValueError(f"{constant} is not valid JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"id": range(1, 21), "amount": [10, 11] * 9 + [10, 500]}).to_csv(
        path, index=False
    )
    return path


def write_rules(tmp_path, maximum):
    path = tmp_path / "rules.json"
    rule = {"type": "range", "column": "amount", "min": 0, "max": maximum}
    path.write_text(json.dumps([rule]), encoding="utf-8")
    return path


def test_validate_saves_json_when_rules_pass(tmp_path, dataset):
    out = tmp_path / "validation.json"
    rules = write_rules(tmp_path, maximum=1000)
    res = runner.invoke(
        app, ["validate", str(dataset), "--rules", str(rules), "--json", str(out)]
    )

    assert res.exit_code == 0, res.output
    assert "Saved JSON validation results" in res.output
    data = read_json(out)
    assert set(data) == {
        "success",
        "total_rules",
        "passed_rules",
        "failed_rules",
        "results",
    }
    assert data["success"] is True
    assert data["passed_rules"] == 1


def test_validate_saves_json_before_failing(tmp_path, dataset):
    out = tmp_path / "validation.json"
    rules = write_rules(tmp_path, maximum=100)
    res = runner.invoke(
        app, ["validate", str(dataset), "--rules", str(rules), "--json", str(out)]
    )

    assert res.exit_code == 1, res.output
    data = read_json(out)
    assert data["success"] is False
    assert data["failed_rules"] == 1
    assert data["results"][0]["passed"] is False
    assert data["results"][0]["violations_count"] == 1


def test_detect_anomalies_saves_json(tmp_path, dataset):
    out = tmp_path / "anomalies.json"
    res = runner.invoke(
        app,
        ["detect-anomalies", str(dataset), "--algorithm", "zscore", "--json", str(out)],
    )

    assert res.exit_code == 0, res.output
    assert "Saved JSON anomaly report" in res.output
    data = read_json(out)
    assert set(data) == {
        "algorithm",
        "evaluated_rows",
        "features_used",
        "contamination_rate",
        "total_anomalies",
        "anomaly_percentage",
        "anomalies",
    }
    assert data["algorithm"] == "ZScore"
    assert data["evaluated_rows"] == 20
    assert [a["row_index"] for a in data["anomalies"]] == [19]


def test_detect_anomalies_saves_json_without_anomalies(tmp_path):
    source = tmp_path / "flat.csv"
    pd.DataFrame({"amount": [10, 11] * 10}).to_csv(source, index=False)
    out = tmp_path / "anomalies.json"
    res = runner.invoke(
        app,
        ["detect-anomalies", str(source), "--algorithm", "zscore", "--json", str(out)],
    )

    assert res.exit_code == 0, res.output
    assert read_json(out)["anomalies"] == []


def test_detect_anomalies_saves_dates_and_missing_values(tmp_path):
    source = tmp_path / "data.parquet"
    pd.DataFrame(
        {
            "amount": [10.0, 11.0] * 10 + [500.0],
            "day": pd.date_range("2026-01-01", periods=21),
            "closed": [pd.Timestamp("2026-02-01")] * 20 + [pd.NaT],
            "units": pd.array([1] * 20 + [None], dtype="Int64"),
            "ratio": [0.5] * 20 + [None],
        }
    ).to_parquet(source)
    out = tmp_path / "anomalies.json"
    res = runner.invoke(
        app,
        ["detect-anomalies", str(source), "--algorithm", "zscore", "--json", str(out)],
    )

    assert res.exit_code == 0, res.output
    row = read_json(out)["anomalies"][0]["data"]
    assert row["amount"] == 500.0
    assert row["day"].startswith("2026-01-21")
    assert row["units"] is None
    assert row["ratio"] is None


@pytest.mark.parametrize("command", ["validate", "detect-anomalies"])
def test_no_json_file_without_the_option(tmp_path, dataset, command):
    runner.invoke(app, [command, str(dataset)])
    assert list(tmp_path.iterdir()) == [dataset]
