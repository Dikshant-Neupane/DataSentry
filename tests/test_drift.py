import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from datasentry.cli import app
from datasentry.core.drift import DriftDetector


def test_identical_distributions_show_no_drift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({"age": rng.normal(30, 5, 200)})
    cur = pd.DataFrame({"age": rng.normal(30, 5, 200)})
    result = DriftDetector(ref, cur).detect()
    assert result["columns"]["age"]["drift"] is False
    assert result["summary"]["drifted_columns"] == 0
    assert result["summary"]["drift_share"] == 0.0


def test_shifted_distributions_show_drift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({"age": rng.normal(30, 5, 200)})
    cur = pd.DataFrame({"age": rng.normal(60, 5, 200)})
    result = DriftDetector(ref, cur).detect()
    col = result["columns"]["age"]
    assert col["drift"] is True
    assert col["ks_statistic"] > 0.5
    assert col["p_value"] < 0.05
    assert result["summary"]["drift_share"] == 1.0


def test_constant_missing_and_non_numeric_do_not_crash():
    ref = pd.DataFrame({
        "const": [1.0] * 50,
        "with_nan": [1.0, np.nan] * 25,
        "label": ["a"] * 50,
        "only_ref": [1.0] * 50,
    })
    cur = pd.DataFrame({
        "const": [1.0] * 50,
        "with_nan": [1.0, np.nan] * 25,
        "label": ["b"] * 50,
    })
    result = DriftDetector(ref, cur).detect()
    assert result["columns"]["const"]["drift"] is False
    assert "label" in result["skipped_columns"]
    assert "only_ref" in result["skipped_columns"]


def test_invalid_alpha_raises():
    df = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ValueError):
        DriftDetector(df, df, alpha=1.5)


def test_cli_drift_json(tmp_path):
    rng = np.random.default_rng(1)
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    pd.DataFrame({"x": rng.normal(0, 1, 100)}).to_csv(ref, index=False)
    pd.DataFrame({"x": rng.normal(5, 1, 100)}).to_csv(cur, index=False)
    out = tmp_path / "drift.json"
    runner = CliRunner()
    res = runner.invoke(app, ["drift", str(ref), str(cur), "--json", str(out)])
    assert res.exit_code == 0, res.output
    data = json.loads(out.read_text())
    assert data["columns"]["x"]["drift"] is True

def test_cli_fail_on_drift_returns_nonzero(tmp_path):
    rng = np.random.default_rng(42)
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"

    pd.DataFrame({"x": rng.normal(0, 1, 200)}).to_csv(ref, index=False)
    pd.DataFrame({"x": rng.normal(50, 1, 200)}).to_csv(cur, index=False)

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["drift", str(ref), str(cur), "--fail-on-drift"],
    )

    assert res.exit_code == 1, res.output


def test_cli_fail_on_drift_returns_zero_without_drift(tmp_path):
    rng = np.random.default_rng(42)
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"

    df = pd.DataFrame({"x": rng.normal(30, 5, 200)})
    df.to_csv(ref, index=False)
    df.to_csv(cur, index=False)

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["drift", str(ref), str(cur), "--fail-on-drift"],
    )

    assert res.exit_code == 0, res.output
