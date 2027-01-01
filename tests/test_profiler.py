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


def test_profiler_handles_mixed_and_all_infinite_values():
    df = pd.DataFrame({
        "mixed": [1.0, 2.0, 3.0, float("inf"), float("-inf")],
        "one_finite": [5.0, float("inf"), float("-inf"), float("nan"), float("inf")],
        "all_inf": [float("inf"), float("-inf"), float("inf"), float("-inf"), float("inf")],
        "nullable_inf": pd.Series([2.0, float("inf"), pd.NA, 4.0, float("-inf")], dtype="Float64"),
    })

    report = DataProfiler(df).run_profile()
    json.dumps(report, allow_nan=False)

    mixed = report["columns"]["mixed"]
    assert mixed["min"] == 1.0
    assert mixed["max"] == 3.0
    assert mixed["mean"] == 2.0
    assert sum(bucket["count"] for bucket in mixed["distribution"]) == 3

    one_finite = report["columns"]["one_finite"]
    assert one_finite["min"] == 5.0
    assert one_finite["max"] == 5.0
    assert one_finite["std"] == 0.0
    assert one_finite["skewness"] is None

    all_inf = report["columns"]["all_inf"]
    assert "min" not in all_inf
    assert "distribution" not in all_inf

    nullable_inf = report["columns"]["nullable_inf"]
    assert nullable_inf["min"] == 2.0
    assert nullable_inf["max"] == 4.0
    assert nullable_inf["null_count"] == 1

    assert report["sample_data"][0]["all_inf"] is None
    assert report["sample_data"][3]["mixed"] is None


def test_sample_data_preserves_large_ids_in_mixed_numeric_rows():
    ids = [2**53, 2**53 + 1] + list(range(9))
    frame = pd.DataFrame(
        {"record id": ids, "amount": [1.5, None] + [2.5] * 9},
        index=[7] * len(ids),
    )

    sample = DataProfiler(frame).run_profile()["sample_data"]
    rows = json.loads(json.dumps(sample, allow_nan=False))

    assert [row["record id"] for row in rows] == ids[:10]
    assert all(type(row["record id"]) is int for row in rows)
    assert rows[0]["amount"] == 1.5
    assert rows[1]["amount"] is None


def test_sample_data_preserves_nullable_integer_ids():
    frame = pd.DataFrame(
        {"id": pd.array([2**53 + 1, None, 3], dtype="Int64"), "value": [1.5, 2.5, 3.5]}
    )

    sample = DataProfiler(frame).run_profile()["sample_data"]

    assert [row["id"] for row in sample] == [2**53 + 1, None, 3]
    json.dumps(sample, allow_nan=False)
