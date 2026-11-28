"""Model and dataset state manager for the Flask backend."""

import os
import threading

import joblib
import pandas as pd

import config
from train_model import train_and_save


class ModelRegistry:
    """Thread-safe holder for loaded ML models, scalers, and active dataset."""

    def __init__(self):
        self._lock = threading.RLock()
        self.churn_model = None
        self.scaler = None
        self.kmeans_model = None
        self.cluster_scaler = None
        self.feature_columns = None
        self.artifacts = None
        self.active_dataset_path = config.DEFAULT_DATASET_PATH
        self._cached_df = None
        self._cached_analytics = None

    def ensure_models_exist(self):
        """Train models from the dataset if any required .pkl artifact is missing."""
        required_files = [
            config.CHURN_MODEL_PATH,
            config.SCALER_PATH,
            config.KMEANS_MODEL_PATH,
            config.CLUSTER_SCALER_PATH,
            config.FEATURE_COLUMNS_PATH,
            config.ARTIFACTS_PATH,
        ]
        if not all(os.path.exists(p) for p in required_files):
            train_and_save(self.active_dataset_path)

    def load_models(self):
        """Load trained models and preprocessing artifacts into memory."""
        with self._lock:
            self.ensure_models_exist()
            self.churn_model = joblib.load(config.CHURN_MODEL_PATH)
            self.scaler = joblib.load(config.SCALER_PATH)
            self.kmeans_model = joblib.load(config.KMEANS_MODEL_PATH)
            self.cluster_scaler = joblib.load(config.CLUSTER_SCALER_PATH)
            self.feature_columns = joblib.load(config.FEATURE_COLUMNS_PATH)
            self.artifacts = joblib.load(config.ARTIFACTS_PATH)

    def get_dataset(self, force_reload=False):
        """Return a copy of the active deduplicated DataFrame with Cluster assignments."""
        with self._lock:
            if self._cached_df is None or force_reload:
                if not os.path.exists(self.active_dataset_path):
                    raise FileNotFoundError(
                        f"Active dataset not found: {self.active_dataset_path}"
                    )
                df = pd.read_csv(self.active_dataset_path)
                df = df.drop_duplicates()
                df = df.dropna(subset=[config.TARGET_COLUMN]).reset_index(drop=True)
                df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].astype(int)

                # Assign clusters using the trained cluster_scaler & kmeans_model
                cluster_cols = self.artifacts["cluster_num_columns"]
                cluster_df = df[cluster_cols].copy()
                for col in cluster_cols:
                    cluster_df[col] = pd.to_numeric(
                        cluster_df[col], errors="coerce"
                    ).fillna(self.artifacts["cluster_num_medians"][col])
                scaled_cluster = self.cluster_scaler.transform(cluster_df)
                df["Cluster"] = self.kmeans_model.predict(scaled_cluster)

                pca_coords = self.artifacts["pca_model"].transform(scaled_cluster)
                df["PCA_1"] = pca_coords[:, 0]
                df["PCA_2"] = pca_coords[:, 1]

                self._cached_df = df
                self._cached_analytics = None
            return self._cached_df

    def set_active_dataset(self, filepath):
        """Switch active dataset path and invalidate cached DataFrame & analytics."""
        with self._lock:
            self.active_dataset_path = filepath
            self._cached_df = None
            self._cached_analytics = None
            return self.get_dataset(force_reload=True)

    def get_cached_analytics(self):
        return self._cached_analytics

    def set_cached_analytics(self, data):
        with self._lock:
            self._cached_analytics = data

    def health_status(self):
        """Return availability status of models and dataset."""
        models_loaded = all(
            [
                self.churn_model is not None,
                self.scaler is not None,
                self.kmeans_model is not None,
                self.cluster_scaler is not None,
                self.artifacts is not None,
            ]
        )
        dataset_available = os.path.exists(self.active_dataset_path)
        return {
            "models_loaded": models_loaded,
            "dataset_available": dataset_available,
            "active_dataset_path": os.path.basename(self.active_dataset_path),
            "model_files": {
                "churn_model.pkl": os.path.exists(config.CHURN_MODEL_PATH),
                "scaler.pkl": os.path.exists(config.SCALER_PATH),
                "kmeans_model.pkl": os.path.exists(config.KMEANS_MODEL_PATH),
                "cluster_scaler.pkl": os.path.exists(config.CLUSTER_SCALER_PATH),
                "feature_columns.pkl": os.path.exists(config.FEATURE_COLUMNS_PATH),
            },
        }


registry = ModelRegistry()
