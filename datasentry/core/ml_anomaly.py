from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


_ALGORITHM_LABELS = {
    "isolation_forest": "IsolationForest",
    "lof": "LOF",
    "zscore": "ZScore",
    "modified_zscore": "ModifiedZScore",
}
_DEFAULT_THRESHOLDS = {
    "zscore": 3.0,
    "modified_zscore": 3.5,
}
_MODIFIED_Z_CONSISTENCY = 0.6745
_MEAN_AD_CONSISTENCY = 1.2533141373155001


def _statistical_z_scores(
    values: np.ndarray,
    modified: bool = False,
) -> np.ndarray:
    """Compute finite per-feature Z-scores or Modified Z-scores safely."""
    if values.size == 0:
        return np.zeros_like(values, dtype=np.float64)

    if not modified:
        center = np.mean(values, axis=0)
        abs_dev = np.abs(values - center)
        scale = np.std(values, axis=0, ddof=0)
    else:
        center = np.median(values, axis=0)
        abs_dev = np.abs(values - center)
        mad = np.median(abs_dev, axis=0)
        mean_ad = np.mean(abs_dev, axis=0)
        # Fall back to MeanAD scaling when >50% of values match (MAD == 0).
        scale = np.where(
            mad > 0,
            mad / _MODIFIED_Z_CONSISTENCY,
            _MEAN_AD_CONSISTENCY * mean_ad,
        )

    scores = np.zeros_like(abs_dev, dtype=np.float64)
    valid = np.isfinite(scale) & (scale > 0)
    np.divide(abs_dev, scale, out=scores, where=valid)
    return scores


class MLAnomalyDetector:
    """
    Machine Learning-Powered Tabular Anomaly Detection.

    Supports Isolation Forest, Local Outlier Factor (LOF), Z-Score,
    and Modified Z-Score (MAD) to identify outliers without labels.
    Isolation Forest is used by default for backward compatibility.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        contamination: float = 0.05,
        random_state: int = 42,
        algorithm: str = "isolation_forest",
        n_neighbors: int = 20,
        threshold: Optional[float] = None,
    ):
        if not isinstance(algorithm, str):
            raise ValueError(
                "Algorithm must be 'isolation_forest', 'lof', "
                "'zscore', or 'modified_zscore'."
            )

        algorithm = algorithm.lower().strip()

        if algorithm not in _ALGORITHM_LABELS:
            raise ValueError(
                "Unsupported algorithm. Choose "
                "'isolation_forest', 'lof', 'zscore', or 'modified_zscore'."
            )

        if not 0 < contamination <= 0.5:
            raise ValueError(
                "Contamination must be greater than 0 and at most 0.5."
            )

        if (
            not isinstance(n_neighbors, int)
            or isinstance(n_neighbors, bool)
            or n_neighbors < 1
        ):
            raise ValueError("n_neighbors must be a positive integer.")

        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float, np.number))
                or not np.isfinite(float(threshold))
                or float(threshold) <= 0
            ):
                raise ValueError(
                    "threshold must be a finite positive number."
                )

        self.df = df.copy()
        self.contamination = contamination
        self.random_state = random_state
        self.algorithm = algorithm
        self.n_neighbors = n_neighbors
        self.threshold = (
            float(threshold)
            if threshold is not None
            else _DEFAULT_THRESHOLDS.get(algorithm, 3.0)
        )

    def detect_anomalies(
        self,
        feature_columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run the selected anomaly detection algorithm on numerical features
        and score every row in the dataset.

        Supported algorithms:
        - isolation_forest: Tree-based anomaly detection.
        - lof: Local density-based anomaly detection.
        - zscore: Standard Z-score deviation from column means.
        - modified_zscore: Median Absolute Deviation (MAD) Z-score.
        """

        if len(self.df) == 0:
            return {
                "error": "Dataset contains no rows for anomaly detection.",
                "total_anomalies": 0,
                "anomalies": [],
            }

        # Select numeric columns
        if feature_columns:
            numeric_cols = [
                c
                for c in feature_columns
                if c in self.df.columns
                and pd.api.types.is_numeric_dtype(self.df[c])
            ]
        else:
            numeric_cols = self.df.select_dtypes(
                include=[np.number]
            ).columns.tolist()

        if len(numeric_cols) == 0:
            return {
                "error": "No numeric features available for ML anomaly detection.",
                "total_anomalies": 0,
                "anomalies": [],
            }

        # Impute missing values with column median for training/scoring
        # Treat infinite values as missing: one inf breaks the mean, the
        # standard deviation and scikit-learn's input checks.
        imputed_df = self.df[numeric_cols].replace([np.inf, -np.inf], np.nan)

        for col in numeric_cols:
            # Nullable integer columns cannot hold a fractional median.
            # Promote the working copy only; preserve the original row data.
            if (
                pd.api.types.is_integer_dtype(imputed_df[col])
                and imputed_df[col].isna().any()
            ):
                imputed_df[col] = imputed_df[col].astype("float64")

            median_val = imputed_df[col].median()

            if pd.isna(median_val):
                median_val = 0

            imputed_df[col] = imputed_df[col].fillna(median_val)

        if self.algorithm in ("zscore", "modified_zscore"):
            feature_z_matrix = _statistical_z_scores(
                imputed_df.to_numpy(dtype=np.float64),
                modified=(self.algorithm == "modified_zscore"),
            )
            anomaly_scores = np.max(feature_z_matrix, axis=1)
            predictions = np.where(anomaly_scores > self.threshold, -1, 1)
        else:
            # Scale features for ML models
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(imputed_df)
            feature_z_matrix = np.abs(X_scaled)

            if self.algorithm == "isolation_forest":
                model = IsolationForest(
                    contamination=self.contamination,
                    random_state=self.random_state,
                    n_estimators=100,
                )

                # -1 = anomaly, 1 = normal
                predictions = model.fit_predict(X_scaled)

                # Lower score = more abnormal
                raw_scores = model.decision_function(X_scaled)
                anomaly_scores = raw_scores.max() - raw_scores

            elif self.algorithm == "lof":
                if len(X_scaled) < 3:
                    return {
                        "error": "LOF requires at least 3 rows for anomaly detection.",
                        "total_anomalies": 0,
                        "anomalies": [],
                    }

                neighbors = min(self.n_neighbors, len(X_scaled) - 1)

                model = LocalOutlierFactor(
                    n_neighbors=neighbors,
                    contamination=self.contamination,
                )

                # -1 = anomaly, 1 = normal
                predictions = model.fit_predict(X_scaled)

                # More negative values indicate stronger local outlier behavior
                raw_scores = model.negative_outlier_factor_
                anomaly_scores = raw_scores.max() - raw_scores

            else:
                return {
                    "error": (
                        "Unsupported algorithm. Choose "
                        "'isolation_forest', 'lof', 'zscore', or 'modified_zscore'."
                    ),
                    "total_anomalies": 0,
                    "anomalies": [],
                }

        # Normalize anomaly scores to 0 (normal) - 1 (highly anomalous)
        min_score = anomaly_scores.min()
        max_score = anomaly_scores.max()

        if max_score > min_score:
            anomaly_scores = (
                (anomaly_scores - min_score) / (max_score - min_score)
            )
        else:
            anomaly_scores = np.zeros_like(anomaly_scores)

        anomaly_indices = np.where(predictions == -1)[0]
        anomalies_list = []

        for idx in anomaly_indices:
            row_data = {}
            # Read each scalar from its column to avoid coercing integer IDs to floats.
            for pos, column in enumerate(self.df.columns):
                value = self.df.iat[idx, pos]
                if pd.isna(value) or (
                    isinstance(value, (float, np.floating)) and np.isinf(value)
                ):
                    # JSON has no infinity, so return it as null.
                    row_data[column] = None
                elif hasattr(value, "item"):
                    row_data[column] = value.item()
                else:
                    row_data[column] = value
            score = round(float(anomaly_scores[idx]), 3)

            # Explainability: identify the feature with the largest deviation
            z_scores = feature_z_matrix[idx]
            top_col_idx = int(np.argmax(z_scores))
            top_feature = numeric_cols[top_col_idx]

            anomalies_list.append(
                {
                    "row_index": int(idx),
                    "anomaly_score": score,
                    "suspected_primary_feature": top_feature,
                    "feature_z_score": round(
                        float(z_scores[top_col_idx]), 2
                    ),
                    "data": row_data,
                }
            )

        # Sort anomalies by score descending
        anomalies_list.sort(
            key=lambda x: x["anomaly_score"],
            reverse=True,
        )

        return {
            "algorithm": _ALGORITHM_LABELS[self.algorithm],
            "evaluated_rows": int(len(self.df)),
            "features_used": numeric_cols,
            "contamination_rate": self.contamination,
            "total_anomalies": len(anomalies_list),
            "anomaly_percentage": round(
                (len(anomalies_list) / max(len(self.df), 1)) * 100,
                2,
            ),
            "anomalies": anomalies_list,
        }
