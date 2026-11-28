"""Training script reproducing the exact AIML_CAPSTONE.ipynb pipeline.

Trains the Random Forest churn classification model, StandardScaler, K-Means
clustering model (k=3), cluster StandardScaler, and 2D PCA model on
ecommerce_customer_churn_dataset.csv, computes genuine train/test metrics, and
persists all artifacts to models/.
"""

import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


def _aggregate_feature_importance(encoded_columns, importances, raw_columns):
    """Aggregate one-hot encoded Random Forest importances to raw feature names."""
    grouped = {col: 0.0 for col in raw_columns}
    for enc_col, imp in zip(encoded_columns, importances):
        matched = None
        if enc_col in grouped:
            matched = enc_col
        else:
            for raw_col in raw_columns:
                if enc_col.startswith(f"{raw_col}_"):
                    matched = raw_col
                    break
        if matched:
            grouped[matched] += float(imp)

    sorted_grouped = sorted(grouped.items(), key=lambda x: x[1], reverse=True)
    top_encoded = sorted(
        [(col, float(imp)) for col, imp in zip(encoded_columns, importances)],
        key=lambda x: x[1],
        reverse=True,
    )[:20]
    return {
        "by_feature": [
            {"feature": name, "importance": round(val, 6)} for name, val in sorted_grouped
        ],
        "by_encoded_feature": [
            {"feature": name, "importance": round(val, 6)} for name, val in top_encoded
        ],
    }


def _downsample_roc(fpr, tpr, thresholds, max_points=100):
    """Downsample ROC curve arrays evenly while preserving endpoints."""
    n = len(fpr)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return {
        "fpr": [round(float(fpr[i]), 5) for i in indices],
        "tpr": [round(float(tpr[i]), 5) for i in indices],
        "thresholds": [
            round(float(thresholds[i]), 5) if np.isfinite(thresholds[i]) else 1.0
            for i in indices
        ],
    }


def train_and_save(dataset_path=None):
    """Run the exact training & clustering pipeline and save model artifacts."""
    csv_path = dataset_path or config.DEFAULT_DATASET_PATH
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    os.makedirs(config.MODELS_DIR, exist_ok=True)

    df = pd.read_csv(csv_path)
    df = df.drop_duplicates()
    df = df.dropna(subset=[config.TARGET_COLUMN])

    # Churn prediction feature/target split (excluding Churned and Lifetime_Value)
    X = df.drop(columns=config.EXCLUDED_FEATURES)
    y = df[config.TARGET_COLUMN].astype(int)

    raw_feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Fill missing numerical values using training set medians
    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    num_medians = {}
    for col in num_cols:
        median_val = float(X_train[col].median())
        num_medians[col] = median_val
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

    # Fill missing categorical values using training set modes
    cat_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()
    cat_modes = {}
    for col in cat_cols:
        mode_val = str(X_train[col].mode()[0])
        cat_modes[col] = mode_val
        X_train[col] = X_train[col].fillna(mode_val)
        X_test[col] = X_test[col].fillna(mode_val)

    # One-hot encode categorical variables exactly as in AIML_CAPSTONE.ipynb
    X_train_encoded = pd.get_dummies(X_train, drop_first=True)
    X_test_encoded = pd.get_dummies(X_test, drop_first=True)
    X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

    encoded_columns = X_train_encoded.columns.tolist()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_encoded)
    X_test_scaled = scaler.transform(X_test_encoded)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    y_train_proba = model.predict_proba(X_train_scaled)[:, 1]

    y_test_pred = model.predict(X_test_scaled)
    y_test_proba = model.predict_proba(X_test_scaled)[:, 1]

    cm = confusion_matrix(y_test, y_test_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_test_proba)
    cls_report = classification_report(y_test, y_test_pred, output_dict=True)

    evaluation_metrics = {
        "model_name": "Random Forest Churn Classifier",
        "algorithm": "RandomForestClassifier(n_estimators=100, random_state=42)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "raw_feature_count": int(len(raw_feature_columns)),
        "encoded_feature_count": int(len(encoded_columns)),
        "train_metrics": {
            "accuracy": round(float(accuracy_score(y_train, y_train_pred)), 6),
            "precision": round(float(precision_score(y_train, y_train_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_train, y_train_pred, zero_division=0)), 6),
            "f1_score": round(float(f1_score(y_train, y_train_pred, zero_division=0)), 6),
            "roc_auc": round(float(roc_auc_score(y_train, y_train_proba)), 6),
        },
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 6),
            "precision": round(float(precision_score(y_test, y_test_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_test, y_test_pred, zero_division=0)), 6),
            "f1_score": round(float(f1_score(y_test, y_test_pred, zero_division=0)), 6),
            "precision_weighted": round(
                float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0)), 6
            ),
            "recall_weighted": round(
                float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0)), 6
            ),
            "f1_weighted": round(
                float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0)), 6
            ),
            "roc_auc": round(float(roc_auc_score(y_test, y_test_proba)), 6),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "roc_curve": _downsample_roc(fpr, tpr, thresholds),
        "feature_importance": _aggregate_feature_importance(
            encoded_columns, model.feature_importances_, raw_feature_columns
        ),
    }

    # K-Means Clustering (numeric features excluding Churned and Lifetime_Value)
    cluster_data = df.select_dtypes(include=np.number).drop(
        columns=config.EXCLUDED_FEATURES
    )
    cluster_num_columns = cluster_data.columns.tolist()
    cluster_num_medians = {
        col: float(cluster_data[col].median()) for col in cluster_num_columns
    }
    cluster_data_filled = cluster_data.fillna(cluster_num_medians)

    cluster_scaler = StandardScaler()
    scaled_cluster_data = cluster_scaler.fit_transform(cluster_data_filled)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_cluster_data)

    pca = PCA(n_components=2)
    pca.fit(scaled_cluster_data)

    # Save exact model files
    joblib.dump(model, config.CHURN_MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)
    joblib.dump(kmeans, config.KMEANS_MODEL_PATH)
    joblib.dump(cluster_scaler, config.CLUSTER_SCALER_PATH)
    joblib.dump(raw_feature_columns, config.FEATURE_COLUMNS_PATH)

    artifacts = {
        "raw_feature_columns": raw_feature_columns,
        "num_cols": num_cols,
        "num_medians": num_medians,
        "cat_cols": cat_cols,
        "cat_modes": cat_modes,
        "encoded_columns": encoded_columns,
        "cluster_num_columns": cluster_num_columns,
        "cluster_num_medians": cluster_num_medians,
        "pca_model": pca,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "evaluation_metrics": evaluation_metrics,
    }
    joblib.dump(artifacts, config.ARTIFACTS_PATH)

    print(f"Dataset shape after dedup: {df.shape}")
    print(f"Test Accuracy: {evaluation_metrics['test_metrics']['accuracy'] * 100:.2f}%")
    print(f"Test ROC-AUC: {evaluation_metrics['test_metrics']['roc_auc']:.4f}")
    print(f"Confusion Matrix: {cm.tolist()}")
    print(f"Cluster counts: {pd.Series(clusters).value_counts().sort_index().to_dict()}")
    print(f"PCA Explained Variance: {artifacts['pca_explained_variance']}")
    print("All models and artifacts saved successfully!")

    return evaluation_metrics


if __name__ == "__main__":
    train_and_save()
