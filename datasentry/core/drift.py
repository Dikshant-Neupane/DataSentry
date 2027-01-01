"""Data drift detection for numeric and categorical columns."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

# A chi-square p-value is unreliable when expected counts fall below this.
MIN_EXPECTED_COUNT = 5


def _column_kind(series: pd.Series) -> Optional[str]:
    dtype = series.dtype
    # Booleans count as numeric in pandas, so they have to be checked first.
    if pd.api.types.is_bool_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        return "categorical"
    return None


def _category_counts(ref: pd.Series, cur: pd.Series) -> pd.DataFrame:
    """Count each category in both samples, with 0 where it does not occur."""
    counts = pd.DataFrame(
        {
            "reference": ref.astype(str).value_counts(),
            "current": cur.astype(str).value_counts(),
        }
    )
    return counts.fillna(0).astype(int).sort_index()


def _group_rare_categories(counts: pd.DataFrame) -> pd.DataFrame:
    """Merge rare categories until every expected count is large enough.

    Returns an empty frame when no category is common enough to test.
    """
    smaller_share = counts.sum().min() / counts.to_numpy().sum()
    rare = counts.sum(axis=1) * smaller_share < MIN_EXPECTED_COUNT
    groups = counts[~rare].reset_index(drop=True)
    if groups.empty or not rare.any():
        return groups

    rest = counts[rare].sum()
    if rest.sum() * smaller_share >= MIN_EXPECTED_COUNT:
        groups.loc[len(groups)] = rest
    else:
        groups.loc[groups.sum(axis=1).idxmin()] += rest
    return groups


def _missingness(ref: pd.Series, cur: pd.Series, alpha: float) -> Dict[str, Any]:
    """Compare missing-value rates with a two-proportion chi-square test."""
    ref_missing = int(ref.isna().sum())
    cur_missing = int(cur.isna().sum())
    table = [
        [ref_missing, len(ref) - ref_missing],
        [cur_missing, len(cur) - cur_missing],
    ]
    # Degenerate tables (nothing missing, or everything missing, on both
    # sides) have identical rates, so there is nothing to test.
    if ref_missing + cur_missing == 0 or table[0][1] + table[1][1] == 0:
        statistic, p_value = 0.0, 1.0
    else:
        result = chi2_contingency(table, correction=False)
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
    return {
        "reference_missing_count": ref_missing,
        "current_missing_count": cur_missing,
        "reference_missing_rate": round(ref_missing / len(ref), 6),
        "current_missing_rate": round(cur_missing / len(cur), 6),
        "chi2_statistic": round(statistic, 6),
        "p_value": round(p_value, 6),
        "drift": bool(p_value < alpha),
    }


class DriftDetector:
    """Compare a reference dataset against a current dataset column by column.

    Shared numeric columns use a two-sample Kolmogorov-Smirnov test. Shared
    text, categorical and boolean columns use a chi-square test on the category
    counts, with rare categories grouped together. Missing-value rates are
    compared separately with a two-proportion chi-square test, so a column
    that becomes mostly missing is flagged even when its remaining values are
    unchanged. A column is flagged as drifted when either p-value falls below
    ``alpha``. The ``test`` field of each column names the value test that was
    used, or ``missingness`` when no value test could run.
    """

    def __init__(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        alpha: float = 0.05,
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1 (exclusive).")
        self.reference = reference.copy()
        self.current = current.copy()
        self.alpha = alpha

    def detect(self) -> Dict[str, Any]:
        columns: Dict[str, Any] = {}
        skipped: Dict[str, str] = {}

        shared = [c for c in self.reference.columns if c in self.current.columns]
        for col in self.reference.columns:
            if col not in self.current.columns:
                skipped[col] = "missing from current dataset"
        for col in self.current.columns:
            if col not in self.reference.columns:
                skipped[col] = "missing from reference dataset"

        for col in shared:
            ref = self.reference[col]
            cur = self.current[col]
            kinds = {_column_kind(ref), _column_kind(cur)}
            if len(ref) == 0 or len(cur) == 0:
                skipped[col] = "no non-missing values"
                continue
            missingness = _missingness(ref, cur, self.alpha)
            ref = ref.dropna()
            cur = cur.dropna()
            if len(ref) == 0 or len(cur) == 0:
                columns[col] = {
                    "test": "missingness",
                    "chi2_statistic": missingness["chi2_statistic"],
                    "p_value": missingness["p_value"],
                    "drift": missingness["drift"],
                    "reference_count": int(len(ref)),
                    "current_count": int(len(cur)),
                    "missingness": missingness,
                }
                continue
            if None in kinds:
                skipped[col] = "unsupported column type"
                continue
            if len(kinds) > 1:
                skipped[col] = "column types do not match"
                continue

            if kinds == {"categorical"}:
                result = self._compare_categories(ref, cur)
                if result is None:
                    if missingness["drift"]:
                        columns[col] = {
                            "test": "missingness",
                            "chi2_statistic": missingness["chi2_statistic"],
                            "p_value": missingness["p_value"],
                            "drift": True,
                            "reference_count": int(len(ref)),
                            "current_count": int(len(cur)),
                            "missingness": missingness,
                        }
                    else:
                        skipped[col] = "too few rows per category"
                else:
                    result["missingness"] = missingness
                    result["drift"] = bool(result["drift"] or missingness["drift"])
                    columns[col] = result
                continue

            ref_values = ref.to_numpy(dtype=float)
            cur_values = cur.to_numpy(dtype=float)
            if np.all(ref_values == ref_values[0]) and np.all(
                cur_values == cur_values[0]
            ):
                statistic = 0.0 if ref_values[0] == cur_values[0] else 1.0
                p_value = 1.0 if statistic == 0.0 else 0.0
            else:
                result = ks_2samp(ref_values, cur_values)
                statistic = float(result.statistic)
                p_value = float(result.pvalue)

            columns[col] = {
                "test": "ks",
                "ks_statistic": round(statistic, 6),
                "p_value": round(p_value, 6),
                "drift": bool(p_value < self.alpha or missingness["drift"]),
                "reference_count": int(len(ref_values)),
                "current_count": int(len(cur_values)),
                "reference_mean": round(float(np.mean(ref_values)), 6),
                "current_mean": round(float(np.mean(cur_values)), 6),
                "missingness": missingness,
            }

        tested = len(columns)
        drifted = sum(1 for c in columns.values() if c["drift"])
        return {
            "alpha": self.alpha,
            "columns": columns,
            "skipped_columns": skipped,
            "summary": {
                "tested_columns": tested,
                "drifted_columns": drifted,
                "drift_share": round(drifted / tested, 6) if tested else 0.0,
                "drift_detected": drifted > 0,
            },
        }

    def _compare_categories(
        self, ref: pd.Series, cur: pd.Series
    ) -> Optional[Dict[str, Any]]:
        counts = _category_counts(ref, cur)
        if len(counts) == 1:
            statistic, p_value = 0.0, 1.0
        else:
            groups = _group_rare_categories(counts)
            if groups.empty:
                return None
            # With a single group left, this gives a statistic of 0 and p = 1.
            result = chi2_contingency(groups.to_numpy(), correction=False)
            statistic = float(result.statistic)
            p_value = float(result.pvalue)

        return {
            "test": "chi_square",
            "chi2_statistic": round(statistic, 6),
            "p_value": round(p_value, 6),
            "drift": bool(p_value < self.alpha),
            "reference_count": int(len(ref)),
            "current_count": int(len(cur)),
            "new_categories": counts.index[counts["reference"] == 0].tolist(),
            "missing_categories": counts.index[counts["current"] == 0].tolist(),
        }
