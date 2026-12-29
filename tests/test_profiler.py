from datasentry.core import profiler
import json
import pytest
import pandas as pd
from datasentry.core.profiler import DataProfiler


@pytest.fixture
def sample_dataframe():
    data = {
        "id": [1, 2, 3, 4, 4],
        "name": ["Alice", "Bob", "Charlie", "David", "David"],
        "email": ["alice@test.com", "bob@test.com", "charlie@test.com", "invalid-email", "invalid-email"],
        "age": [25, 30, -5, 40, 40],
        "salary": [50000.0, 70000.0, None, 120000.0, 120000.0],
    }
    return pd.DataFrame(data)

@pytest.fixture
def sample_parquet(tmp_path, sample_dataframe):
    filepath=tmp_path / "sample.parquet"
    sample_dataframe.to_parquet(filepath, index=False)
    return filepath


def test_profiler_summary(sample_dataframe):
    profiler = DataProfiler(sample_dataframe)
    report = profiler.run_profile()

    assert report["summary"]["row_count"] == 5
    assert report["summary"]["column_count"] == 5
    assert report["summary"]["duplicate_rows"] == 1
    assert report["summary"]["total_missing_cells"] == 1


@pytest.mark.parametrize(
    "values",
    [
        [5, 5, 5, 5],
        [0.1] * 7,
        [None, 3.0, 3.0, 3.0],
    ],
)
def test_constant_column_skewness_is_json_serializable(values):
    report = DataProfiler(pd.DataFrame({"numeric": values})).run_profile()

    assert report["columns"]["numeric"]["skewness"] is None
    json.dumps(report, allow_nan=False)


def test_profiler_semantic_inference(sample_dataframe):
    profiler = DataProfiler(sample_dataframe)
    report = profiler.run_profile()

    cols = report["columns"]
    assert cols["email"]["semantic_type"] == "email"
    assert cols["age"]["semantic_type"] == "numeric"


def test_profiler_quality_score(sample_dataframe):
    profiler = DataProfiler(sample_dataframe)
    score_data = profiler.calculate_quality_score()

    assert 0 <= score_data["score"] <= 100
    assert score_data["grade"] in ["A", "B", "C", "D", "F"]


def test_profiler_from_parquet(tmp_path, sample_dataframe):
    """creating a temprory Parquet file"""
    filepath = tmp_path / "sample.parquet"
    sample_dataframe.to_parquet(filepath, index=False)

    profiler = DataProfiler.from_parquet(str(filepath))
    pd.testing.assert_frame_equal(profiler.df, sample_dataframe)
    report = profiler.run_profile()
    assert report["summary"]["row_count"] == 5
    assert report["summary"]["column_count"] == 5
    assert report["summary"]["duplicate_rows"] == 1
    assert report["summary"]["total_missing_cells"] == 1

def test_parquet_profiler_summary(sample_parquet):
    profiler = DataProfiler.from_parquet(str(sample_parquet))
    report = profiler.run_profile()

    assert report["summary"]["row_count"] == 5
    assert report["summary"]["column_count"] == 5
    assert report["summary"]["duplicate_rows"] == 1
    assert report["summary"]["total_missing_cells"] == 1


def test_parquet_profiler_semantic_inference(sample_parquet):
    profiler = DataProfiler.from_parquet(str(sample_parquet))
    report = profiler.run_profile()

    cols = report["columns"]
    assert cols["email"]["semantic_type"] == "email"
    assert cols["age"]["semantic_type"] == "numeric"


def test_parquet_profiler_quality_score(sample_parquet):
    profiler = DataProfiler.from_parquet(str(sample_parquet))
    score_data = profiler.calculate_quality_score()

    assert 0 <= score_data["score"] <= 100
    assert score_data["grade"] in ["A", "B", "C", "D", "F"]


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_boolean_profile_counts_categories(dtype):
    values = [True, False, True]
    if dtype == "boolean":
        values.append(pd.NA)
    df = pd.DataFrame({"enabled": pd.Series(values, dtype=dtype)})
    column = DataProfiler(df).run_profile()["columns"]["enabled"]

    assert column["semantic_type"] == "boolean"
    assert column["top_values"] == {"True": 2, "False": 1}
    assert column["null_count"] == int(dtype == "boolean")
