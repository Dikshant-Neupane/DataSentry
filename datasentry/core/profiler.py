import math
import re
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats


def _finite_float(value: Any, decimals: Optional[int] = None) -> Optional[float]:
    """Convert numeric scalar to a finite float (optionally rounded), or None."""
    num = float(value)
    if not math.isfinite(num):
        return None
    return round(num, decimals) if decimals is not None else num


def _sanitize_sample_value(value: Any) -> Any:
    """Convert a DataFrame scalar into a JSON-compliant Python value."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def _name_tokens(name):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", str(name))  # HTTPAge -> HTTP Age
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)  # customerAge -> customer Age
    return set(re.findall(r"[a-z]+", s.lower()))

class DataProfiler:
    """
    Core Statistical & Semantic Data Profiler.
    Calculates distributions, cardinality, null metrics, correlations,
    and a holistic Data Quality Score (0 - 100).
    """

    EMAIL_REGEX = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")
    DATE_REGEX = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$")

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    @classmethod
    def from_csv(cls, filepath: str, **kwargs) -> "DataProfiler":
        df = pd.read_csv(filepath, **kwargs)
        return cls(df)

    @classmethod
    def from_parquet(cls, filepath: str, **kwargs) -> "DataProfiler":
        """Load a Parquet file and initialize the profiler"""
        df = pd.read_parquet(filepath, **kwargs)
        return cls(df)

    def infer_semantic_type(self, series: pd.Series) -> str:
        """Infer semantic type beyond basic pandas dtypes."""
        non_null = series.dropna().astype(str)
        if len(non_null) == 0:
            return "empty"

        sample = non_null.head(100)
        email_matches = sum(bool(self.EMAIL_REGEX.match(val.strip())) for val in sample)
        if email_matches / len(sample) >= 0.5:
            return "email"

        date_matches = sum(bool(self.DATE_REGEX.match(val.strip())) for val in sample)
        if date_matches / len(sample) >= 0.5:
            return "date_string"

        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            if series.nunique() <= 2 and set(series.dropna().unique()).issubset({0, 1}):
                return "binary_indicator"
            return "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        elif series.nunique() / max(len(series), 1) < 0.1:
            return "categorical"
        return "text"

    def profile_columns(self) -> Dict[str, Dict[str, Any]]:
        """Compute detailed column-level metrics."""
        cols_profile = {}
        total_rows = len(self.df)

        for col in self.df.columns:
            series = self.df[col]
            null_count = int(series.isnull().sum())
            null_pct = round((null_count / total_rows) * 100, 2) if total_rows > 0 else 0
            distinct_count = int(series.nunique(dropna=True))
            semantic_type = self.infer_semantic_type(series)

            col_meta: Dict[str, Any] = {
                "name": col,
                "pandas_dtype": str(series.dtype),
                "semantic_type": semantic_type,
                "null_count": null_count,
                "null_percentage": null_pct,
                "distinct_count": distinct_count,
                "distinct_percentage": round((distinct_count / total_rows) * 100, 2) if total_rows > 0 else 0,
            }

            if (
                pd.api.types.is_numeric_dtype(series)
                and not pd.api.types.is_bool_dtype(series)
                and distinct_count > 0
            ):
                clean_num = series.dropna()
                finite_num = clean_num[np.isfinite(clean_num)]
                if len(finite_num) > 0:
                    finite_distinct = int(finite_num.nunique())
                    skewness = None if finite_distinct == 1 else 0.0
                    if finite_distinct > 1 and len(finite_num) > 2:
                        skewness = _finite_float(stats.skew(finite_num), 2)

                    col_meta.update({
                        "min": _finite_float(finite_num.min()),
                        "max": _finite_float(finite_num.max()),
                        "mean": _finite_float(finite_num.mean(), 2),
                        "std": _finite_float(finite_num.std(), 2) if len(finite_num) > 1 else 0.0,
                        "median": _finite_float(finite_num.median(), 2),
                        "q25": _finite_float(finite_num.quantile(0.25), 2),
                        "q75": _finite_float(finite_num.quantile(0.75), 2),
                        "zeros_count": int((finite_num == 0).sum()),
                        "skewness": skewness,
                    })
                    # Sample distribution buckets for charts
                    try:
                        counts, bin_edges = np.histogram(finite_num, bins=10)
                    except ValueError:
                        col_meta["distribution"] = []
                    else:
                        col_meta["distribution"] = [
                            {
                                "bin": f"{round(float(bin_edges[i]), 1)} - {round(float(bin_edges[i+1]), 1)}",
                                "count": int(counts[i]),
                            }
                            for i in range(len(counts))
                        ]
            else:
                # Categorical / text frequencies
                top_values = series.value_counts(dropna=True).head(5).to_dict()
                col_meta["top_values"] = {str(k): int(v) for k, v in top_values.items()}

            cols_profile[col] = col_meta

        return cols_profile

    def correlation_matrix(self) -> Dict[str, Dict[str, float]]:
        """Calculate Pearson correlation for numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return {}
        corr = numeric_df.corr().fillna(0).round(2)
        return corr.to_dict()

    def calculate_quality_score(self) -> Dict[str, Any]:
        """
        Calculate an aggregated Data Quality Score (0 to 100).
        Pillars: Completeness (40%), Uniqueness (30%), Validity/Plausibility (30%).
        """
        total_cells = self.df.shape[0] * self.df.shape[1]
        if total_cells == 0:
            return {"score": 100, "grade": "A+", "pillars": {}}

        # 1. Completeness
        null_cells = int(self.df.isnull().sum().sum())
        completeness = max(0.0, 100.0 - (null_cells / total_cells * 100))

        # 2. Uniqueness
        dup_rows = int(self.df.duplicated().sum())
        total_rows = len(self.df)
        uniqueness = max(0.0, 100.0 - ((dup_rows / total_rows * 100) if total_rows > 0 else 0))

        # 3. Validity (heuristic: basic type consistency & negative numeric warnings)
        validity_deductions = 0
        for col in self.df.select_dtypes(include=[np.number]).columns:
            # e.g. age or salary should rarely be negative
            if "age" in _name_tokens(col) or "price" in col.lower() or "salary" in col.lower():
                neg_count = (self.df[col] < 0).sum()
                if neg_count > 0:
                    validity_deductions += min(15, neg_count * 5)

        validity = max(0.0, 100.0 - validity_deductions)

        # Weighted aggregate score
        final_score = round(0.40 * completeness + 0.30 * uniqueness + 0.30 * validity, 1)

        grade = "A"
        if final_score < 60:
            grade = "F"
        elif final_score < 70:
            grade = "D"
        elif final_score < 80:
            grade = "C"
        elif final_score < 90:
            grade = "B"

        return {
            "score": final_score,
            "grade": grade,
            "pillars": {
                "completeness": round(completeness, 1),
                "uniqueness": round(uniqueness, 1),
                "validity": round(validity, 1),
            },
        }

    def generate_cleaning_suggestions(self) -> List[Dict[str, str]]:
        """Generate automated intelligent cleaning recommendations."""
        suggestions = []
        dup_count = int(self.df.duplicated().sum())
        if dup_count > 0:
            suggestions.append({
                "type": "deduplication",
                "severity": "medium",
                "message": f"Found {dup_count} exact duplicate rows. Consider dropping duplicates via `df.drop_duplicates()`.",
            })

        for col in self.df.columns:
            null_count = int(self.df[col].isnull().sum())
            if null_count > 0:
                pct = round((null_count / len(self.df)) * 100, 1)
                if pct > 40:
                    suggestions.append({
                        "type": "drop_column",
                        "severity": "high",
                        "message": f"Column '{col}' has {pct}% missing values. Consider dropping or reviewing collection pipeline.",
                    })
                elif pd.api.types.is_numeric_dtype(self.df[col]):
                    suggestions.append({
                        "type": "imputation",
                        "severity": "low",
                        "message": f"Column '{col}' has {null_count} nulls. Recommend median or iterative ML imputation.",
                    })

        return suggestions

    def run_profile(self) -> Dict[str, Any]:
        """Execute full profiling suite and return structured JSON."""
        sample_data = [
            {
                column: _sanitize_sample_value(value)
                for column, value in zip(self.df.columns, row)
            }
            for row in self.df.head(10).itertuples(index=False, name=None)
        ]

        return {
            "summary": {
                "row_count": int(self.df.shape[0]),
                "column_count": int(self.df.shape[1]),
                "duplicate_rows": int(self.df.duplicated().sum()),
                "total_missing_cells": int(self.df.isnull().sum().sum()),
                "memory_usage_kb": round(self.df.memory_usage(deep=True).sum() / 1024, 2),
            },
            "quality_score": self.calculate_quality_score(),
            "columns": self.profile_columns(),
            "correlations": self.correlation_matrix(),
            "cleaning_suggestions": self.generate_cleaning_suggestions(),
            "sample_data": sample_data,
        }

