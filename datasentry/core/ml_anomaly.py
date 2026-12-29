from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


class MLAnomalyDetector:
    """
    Machine Learning-Powered Tabular Anomaly Detection.

    Supports Isolation Forest and Local Outlier Factor (LOF)
    to identify multivariate outliers without requiring labels.
    Isolation Forest is used by default for backward compatibility.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        contamination: float = 0.05,
        random_state: int = 42,
        algorithm: str = "isolation_forest",
        n_neighbors: int = 20,
    ):
        if not isinstance(algorithm, str):
            raise ValueError(
                "Algorithm must be 'isolation_forest' or 'lof'."
            )

        algorithm = algorithm.lower().strip()

        if algorithm not in ("isolation_forest", "lof"):
            raise ValueError(
                "Unsupported algorithm. Choose "
                "'isolation_forest' or 'lof'."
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

        self.df = df.copy()
        self.contamination = contamination
        self.random_state = random_state
        self.algorithm = algorithm
        self.n_neighbors = n_neighbors

    def detect_anomalies(
        self,
        feature_columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train the selected unsupervised anomaly detection algorithm
        on numerical features and score every row in the dataset.

        Supported algorithms:
        - isolation_forest: Tree-based anomaly detection.
        - lof: Local density-based anomaly detection.
        """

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

        # Impute missing values with column median for ML training
        imputed_df = self.df[numeric_cols].copy()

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

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(imputed_df)

        # Train selected anomaly detection algorithm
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
                    "'isolation_forest' or 'lof'."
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
                if pd.isna(value):
                    row_data[column] = None
                elif hasattr(value, "item"):
                    row_data[column] = value.item()
                else:
                    row_data[column] = value
            score = round(float(anomaly_scores[idx]), 3)

            # Explainability: identify the feature with the largest
            # standardized deviation from the dataset mean
            z_scores = np.abs(X_scaled[idx])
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
            "algorithm": (
                "LOF"
                if self.algorithm == "lof"
                else "IsolationForest"
            ),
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
