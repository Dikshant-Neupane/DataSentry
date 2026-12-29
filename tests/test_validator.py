import pytest
import pandas as pd
from datasentry.core.validator import DataValidator


@pytest.fixture
def sample_dataframe():
    data = {
        "id": [1, 2, 3],
        "email": ["valid@test.com", "another@domain.org", "bad-email"],
        "age": [25, 45, -2],
        "status": ["active", "pending", "unknown"],
    }
    return pd.DataFrame(data)


def test_validator_rules(sample_dataframe):
    rules = [
        {"type": "not_null", "column": "id"},
        {"type": "range", "column": "age", "min": 0, "max": 120},
        {"type": "allowed_values", "column": "status", "values": ["active", "pending"]},
    ]

    validator = DataValidator(sample_dataframe, rules)
    result = validator.validate()

    assert result["total_rules"] == 3
    assert result["failed_rules"] == 2
    assert result["passed_rules"] == 1
    assert result["success"] is False


def test_validator_rejects_invalid_numbers_in_range(sample_dataframe):
    sample_dataframe["age"] = ["25", "invalid", "-2"]
    result = DataValidator(
        sample_dataframe,
        [{"type": "range", "column": "age", "min": 0, "max": 120}],
    ).validate()

    assert result["failed_rules"] == 1
    assert result["results"][0]["violations_count"] == 2


def test_validator_rejects_invalid_regex():
    result = DataValidator(
        pd.DataFrame({"email": ["test@example.com"]}),
        [{"type": "regex", "column": "email", "pattern": "["}],
    ).validate()

    assert result["success"] is False
    assert "Invalid regex pattern" in result["results"][0]["error_message"]


def test_validator_rejects_unknown_rule_type():
    result = DataValidator(
        pd.DataFrame({"value": [1]}),
        [{"type": "unknown", "column": "value"}],
    ).validate()

    assert result["success"] is False
    assert "Unsupported validation rule type" in result["results"][0]["error_message"]
@pytest.mark.parametrize(
    "preset, values",
    [
        ("phone", ["+919876543210", "9876543210"]),
        ("ssn", ["123-45-6789", "987-65-4321"]),
        ("postal_code", ["10001", "90210-1234"]),
    ],
)
def test_validator_accepts_regex_presets(preset, values):
    result = DataValidator(
        pd.DataFrame({"value": values}),
        [{"type": "regex", "column": "value", "preset": preset}],
    ).validate()

    assert result["success"] is True
    assert result["results"][0]["violations_count"] == 0


@pytest.mark.parametrize(
    "preset, value",
    [
        ("phone", "abc123"),
        ("ssn", "123456789"),
        ("postal_code", "ABCDE"),
    ],
)
def test_validator_rejects_invalid_preset_values(preset, value):
    result = DataValidator(
        pd.DataFrame({"value": [value]}),
        [{"type": "regex", "column": "value", "preset": preset}],
    ).validate()

    assert result["success"] is False
    assert result["results"][0]["violations_count"] == 1


def test_validator_rejects_unknown_preset():
    result = DataValidator(
        pd.DataFrame({"value": ["12345"]}),
        [{"type": "regex", "column": "value", "preset": "unknown"}],
    ).validate()

    assert result["success"] is False
    assert "Unknown regex preset" in result["results"][0]["error_message"]


@pytest.mark.parametrize("rule", [
    {"type": "allowed_values", "values": ["ok"]},
    {"type": "regex", "pattern": "^ok$"},
])
def test_violation_samples_exclude_valid_rows_with_same_index(rule):
    df = pd.DataFrame({"status": ["ok", None, "bad", "wrong"]}, index=[7] * 4)
    result = DataValidator(df, [dict(rule, column="status")]).validate()["results"][0]

    assert result["violations_count"] == 2
    assert result["violation_indices"] == [7, 7]
    assert result["sample_violating_values"] == ["bad", "wrong"]
