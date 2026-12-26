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
