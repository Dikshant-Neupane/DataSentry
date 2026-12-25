"""Data drift detection with the two-sample Kolmogorov-Smirnov test."""

from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class DriftDetector:
    """Compare a reference dataset against a current dataset column by column.

    For each shared numeric column a two-sample Kolmogorov-Smirnov test
    checks whether both samples come from the same distribution. A column
    is flagged as drifted when the p-value falls below ``alpha``.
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
            if not (
                pd.api.types.is_numeric_dtype(ref)
                and pd.api.types.is_numeric_dtype(cur)
            ):
                skipped[col] = "non-numeric column"
                continue

            ref_values = ref.dropna().to_numpy(dtype=float)
            cur_values = cur.dropna().to_numpy(dtype=float)
            if len(ref_values) == 0 or len(cur_values) == 0:
                skipped[col] = "no non-missing values"
                continue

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
                "ks_statistic": round(statistic, 6),
                "p_value": round(p_value, 6),
                "drift": bool(p_value < self.alpha),
                "reference_count": int(len(ref_values)),
                "current_count": int(len(cur_values)),
                "reference_mean": round(float(np.mean(ref_values)), 6),
                "current_mean": round(float(np.mean(cur_values)), 6),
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
