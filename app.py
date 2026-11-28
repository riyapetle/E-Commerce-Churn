"""Flask application for the AI-Powered E-Commerce Customer Churn & Segmentation System."""

import os
from datetime import datetime, timezone

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

import config
from utils import db
from utils.analytics import build_csv_report, compute_dashboard_and_analytics
from utils.model_loader import registry
from utils.preprocessing import (
    classify_risk,
    generate_retention_suggestions,
    parse_and_validate_customer_input,
    preprocess_for_clustering,
    preprocess_for_prediction,
    validate_dataset,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
app.config["SECRET_KEY"] = config.SECRET_KEY


def bootstrap_application():
    """Initialize models, SQLite database, and initial customer/dataset records."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.DATABASE_DIR, exist_ok=True)

    registry.load_models()
    db.init_db()

    # Sync model metrics into SQLite
    db.sync_model_info(registry.artifacts["evaluation_metrics"])

    # Seed dataset metadata and customers table on first run
    active_ds = db.get_active_dataset_record()
    if active_ds is None:
        raw_df = pd.read_csv(config.DEFAULT_DATASET_PATH)
        validation = validate_dataset(raw_df)
        db.record_dataset_metadata(
            filename=os.path.basename(config.DEFAULT_DATASET_PATH),
            filepath=config.DEFAULT_DATASET_PATH,
            row_count=validation["row_count"],
            col_count=validation["col_count"],
            duplicate_count=validation["duplicate_count"],
            missing_summary=validation["missing_summary"],
        )
        df = registry.get_dataset()
        db.sync_customers_table(df)
    else:
        if os.path.exists(active_ds["filepath"]):
            registry.active_dataset_path = active_ds["filepath"]
        registry.get_dataset()


# ---------------------------------------------------------------------------
# Web Page Routes
# ---------------------------------------------------------------------------


@app.route("/")
@app.route("/dashboard")
def dashboard_page():
    return render_template("dashboard.html", active_page="dashboard")


@app.route("/index")
def index_page():
    return render_template("index.html", active_page="dashboard")


@app.route("/behaviour")
def behaviour_page():
    return render_template(
        "behaviour.html",
        active_page="behaviour",
        countries=sorted(config.COUNTRY_CITIES.keys()),
        genders=config.GENDERS,
        quarters=config.SIGNUP_QUARTERS,
    )


@app.route("/prediction")
def prediction_page():
    return render_template(
        "prediction.html",
        active_page="prediction",
        country_cities=config.COUNTRY_CITIES,
        genders=config.GENDERS,
        quarters=config.SIGNUP_QUARTERS,
    )


@app.route("/segmentation")
def segmentation_page():
    return render_template("segmentation.html", active_page="segmentation")


@app.route("/analytics")
def analytics_page():
    return render_template("analytics.html", active_page="analytics")


@app.route("/dataset")
def dataset_page():
    return render_template(
        "dataset.html",
        active_page="dataset",
        expected_columns=config.EXPECTED_DATASET_COLUMNS,
    )


@app.route("/about")
def about_page():
    return render_template("about.html", active_page="about")


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------


@app.route("/api/health", methods=["GET"])
def api_health():
    """Check backend, SQLite database, dataset, and ML model availability."""
    try:
        health = registry.health_status()
        conn = db.get_connection()
        customer_count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        pred_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()

        status_ok = health["models_loaded"] and health["dataset_available"]
        return jsonify(
            {
                "status": "healthy" if status_ok else "degraded",
                "database_connected": True,
                "db_customer_rows": int(customer_count),
                "prediction_history_count": int(pred_count),
                **health,
            }
        ), (200 if status_ok else 503)
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    """Return actual dataset KPIs, chart data, recent activity, and predictions."""
    try:
        analytics = compute_dashboard_and_analytics(registry)
        active_dataset = db.get_active_dataset_record()
        recent_predictions = db.get_recent_predictions(limit=5)
        model_test = registry.artifacts["evaluation_metrics"]["test_metrics"]
        return jsonify(
            {
                "summary": analytics["summary"],
                "churn_distribution": analytics["churn_distribution"],
                "activity_comparison": analytics["activity_comparison"],
                "cart_abandonment_overview": analytics["cart_abandonment_overview"],
                "recent_customers": analytics["recent_customers"],
                "recent_predictions": recent_predictions,
                "active_dataset": active_dataset,
                "model_accuracy_pct": round(model_test["accuracy"] * 100, 2),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to load dashboard data: {exc}"}), 500


@app.route("/api/customers", methods=["GET"])
def api_customers():
    """Return paginated and filtered customer records from SQLite."""
    try:
        page = max(1, request.args.get("page", default=1, type=int))
        per_page = min(100, max(5, request.args.get("per_page", default=20, type=int)))
        search = request.args.get("search", default="", type=str).strip()
        country = request.args.get("country", default="", type=str).strip()
        gender = request.args.get("gender", default="", type=str).strip()
        churned = request.args.get("churned", default="", type=str).strip()
        cluster = request.args.get("cluster", default="", type=str).strip()
        signup_quarter = request.args.get("signup_quarter", default="", type=str).strip()
        sort_by = request.args.get("sort_by", default="id", type=str).strip()
        sort_dir = request.args.get("sort_dir", default="asc", type=str).strip()

        data = db.query_customers(
            page=page,
            per_page=per_page,
            search=search,
            country=country,
            gender=gender,
            churned=churned,
            cluster=cluster,
            signup_quarter=signup_quarter,
            sort_by=sort_by,
            sort_dir=sort_dir,
        )
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": f"Failed to fetch customer records: {exc}"}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Predict customer churn using the trained Random Forest model and assign K-Means cluster."""
    try:
        if not registry.health_status()["models_loaded"]:
            return jsonify({"error": "ML models are not loaded on the server."}), 503

        payload = request.get_json(silent=True)
        cleaned = parse_and_validate_customer_input(payload)

        X_scaled = preprocess_for_prediction(
            cleaned, registry.artifacts, registry.scaler
        )
        pred_class = int(registry.churn_model.predict(X_scaled)[0])
        if hasattr(registry.churn_model, "predict_proba"):
            proba = float(registry.churn_model.predict_proba(X_scaled)[0][1])
        else:
            proba = float(pred_class)

        cluster_scaled = preprocess_for_clustering(
            cleaned, registry.artifacts, registry.cluster_scaler
        )
        assigned_cluster = int(registry.kmeans_model.predict(cluster_scaled)[0])
        pca_coords = registry.artifacts["pca_model"].transform(cluster_scaled)[0]

        risk = classify_risk(proba)
        suggestions = generate_retention_suggestions(cleaned, proba, assigned_cluster)

        pred_id, created_at = db.save_prediction(
            customer_inputs=cleaned,
            predicted_churn=pred_class,
            churn_probability=proba,
            risk_level=risk["level"],
            assigned_cluster=assigned_cluster,
            retention_suggestions=suggestions,
        )

        return jsonify(
            {
                "prediction_id": pred_id,
                "created_at": created_at,
                "predicted_churn": pred_class,
                "prediction_label": "Churn" if pred_class == 1 else "Not Churn",
                "churn_probability": round(proba, 4),
                "churn_probability_pct": round(proba * 100, 2),
                "risk": risk,
                "assigned_cluster": assigned_cluster,
                "pca_coordinates": {
                    "pca_1": round(float(pca_coords[0]), 4),
                    "pca_2": round(float(pca_coords[1]), 4),
                },
                "customer_details": cleaned,
                "retention_suggestions": suggestions,
            }
        )
    except ValueError as val_err:
        return jsonify({"error": str(val_err)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/api/predictions/history", methods=["GET"])
def api_predictions_history():
    """Return recent predictions stored in SQLite."""
    try:
        limit = min(50, max(1, request.args.get("limit", default=10, type=int)))
        return jsonify({"predictions": db.get_recent_predictions(limit=limit)})
    except Exception as exc:
        return jsonify({"error": f"Failed to fetch prediction history: {exc}"}), 500


@app.route("/api/segments", methods=["GET"])
def api_segments():
    """Return K-Means cluster statistics and PCA 2D visualization coordinates."""
    try:
        analytics = compute_dashboard_and_analytics(registry)
        return jsonify(
            {
                "clusters": analytics["clusters"],
                "pca": analytics["pca"],
                "total_customers": analytics["summary"]["total_customers"],
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to compute customer segments: {exc}"}), 500


@app.route("/api/segment", methods=["POST"])
def api_segment():
    """Assign a single customer record to Cluster 0, 1, or 2 using K-Means."""
    try:
        if not registry.health_status()["models_loaded"]:
            return jsonify({"error": "Clustering models are not loaded."}), 503

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        cluster_cols = registry.artifacts["cluster_num_columns"]
        cleaned_cluster = {}
        for col in cluster_cols:
            raw_val = payload.get(col)
            if raw_val is None or str(raw_val).strip() == "":
                cleaned_cluster[col] = registry.artifacts["cluster_num_medians"][col]
            else:
                try:
                    cleaned_cluster[col] = float(raw_val)
                except (TypeError, ValueError):
                    return jsonify({"error": f"'{col}' must be a valid number."}), 400

        cluster_scaled = preprocess_for_clustering(
            cleaned_cluster, registry.artifacts, registry.cluster_scaler
        )
        assigned_cluster = int(registry.kmeans_model.predict(cluster_scaled)[0])
        pca_coords = registry.artifacts["pca_model"].transform(cluster_scaled)[0]

        analytics = compute_dashboard_and_analytics(registry)
        cluster_profile = next(
            (c for c in analytics["clusters"] if c["cluster_id"] == assigned_cluster),
            None,
        )

        return jsonify(
            {
                "assigned_cluster": assigned_cluster,
                "cluster_label": f"Cluster {assigned_cluster}",
                "cluster_profile": cluster_profile,
                "pca_coordinates": {
                    "pca_1": round(float(pca_coords[0]), 4),
                    "pca_2": round(float(pca_coords[1]), 4),
                },
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Segmentation failed: {exc}"}), 500


@app.route("/api/model-metrics", methods=["GET"])
def api_model_metrics():
    """Return genuine training and test evaluation metrics from the trained model."""
    try:
        if not registry.artifacts or "evaluation_metrics" not in registry.artifacts:
            return jsonify({"error": "Model evaluation metrics not available."}), 503
        return jsonify(registry.artifacts["evaluation_metrics"])
    except Exception as exc:
        return jsonify({"error": f"Failed to retrieve model metrics: {exc}"}), 500


@app.route("/api/analytics", methods=["GET"])
def api_analytics():
    """Return full dataset analytics and model evaluation metrics for charts."""
    try:
        analytics = compute_dashboard_and_analytics(registry)
        metrics = registry.artifacts["evaluation_metrics"]
        return jsonify(
            {
                "analytics": analytics,
                "model_metrics": metrics,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to load analytics: {exc}"}), 500


@app.route("/api/reports/download", methods=["GET"])
def api_download_report():
    """Export genuine analytics, clusters, predictions, or metrics as CSV."""
    try:
        report_type = request.args.get("type", default="clusters", type=str).strip()
        csv_content, filename = build_csv_report(report_type, registry, db)
        return Response(
            csv_content,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to generate CSV report: {exc}"}), 500


@app.route("/api/dataset/info", methods=["GET"])
def api_dataset_info():
    """Return active dataset schema summary, preview rows, and upload history."""
    try:
        active_record = db.get_active_dataset_record()
        history = db.get_dataset_history(limit=10)
        df = registry.get_dataset()
        preview_df = df.head(15).fillna("NaN")
        return jsonify(
            {
                "active_dataset": active_record,
                "history": history,
                "preview_columns": preview_df.columns.tolist(),
                "preview_rows": preview_df.to_dict(orient="records"),
                "expected_columns": config.EXPECTED_DATASET_COLUMNS,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to load dataset information: {exc}"}), 500


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload, validate, and activate a CSV dataset matching the expected schema."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part provided under key 'file'."}), 400

        file = request.files["file"]
        if not file or file.filename == "":
            return jsonify({"error": "Please select a CSV file to upload."}), 400

        filename = secure_filename(file.filename)
        if not filename.lower().endswith(".csv"):
            return jsonify({"error": "Only .csv files are supported."}), 400

        os.makedirs(config.UPLOAD_DIR, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        saved_name = f"{timestamp}_{filename}"
        saved_path = os.path.join(config.UPLOAD_DIR, saved_name)
        file.save(saved_path)

        try:
            uploaded_df = pd.read_csv(saved_path)
        except Exception as parse_err:
            os.remove(saved_path)
            return jsonify({"error": f"Could not parse CSV file: {parse_err}"}), 400

        validation = validate_dataset(uploaded_df)
        if not validation["is_valid"]:
            os.remove(saved_path)
            return (
                jsonify(
                    {
                        "error": "Dataset validation failed against expected model schema.",
                        "validation": validation,
                    }
                ),
                400,
            )

        # Activate dataset, recompute clusters, sync SQLite
        active_df = registry.set_active_dataset(saved_path)
        db.record_dataset_metadata(
            filename=filename,
            filepath=saved_path,
            row_count=validation["row_count"],
            col_count=validation["col_count"],
            duplicate_count=validation["duplicate_count"],
            missing_summary=validation["missing_summary"],
        )
        db.sync_customers_table(active_df)
        analytics = compute_dashboard_and_analytics(registry)

        return jsonify(
            {
                "message": "Dataset uploaded, validated, and activated successfully.",
                "filename": filename,
                "validation": validation,
                "active_rows_after_cleaning": int(len(active_df)),
                "summary": analytics["summary"],
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Upload failed: {exc}"}), 500


@app.route("/api/dataset/reset", methods=["POST"])
def api_dataset_reset():
    """Restore the original capstone dataset as the active dataset."""
    try:
        raw_df = pd.read_csv(config.DEFAULT_DATASET_PATH)
        validation = validate_dataset(raw_df)
        active_df = registry.set_active_dataset(config.DEFAULT_DATASET_PATH)
        db.record_dataset_metadata(
            filename=os.path.basename(config.DEFAULT_DATASET_PATH),
            filepath=config.DEFAULT_DATASET_PATH,
            row_count=validation["row_count"],
            col_count=validation["col_count"],
            duplicate_count=validation["duplicate_count"],
            missing_summary=validation["missing_summary"],
        )
        db.sync_customers_table(active_df)
        analytics = compute_dashboard_and_analytics(registry)
        return jsonify(
            {
                "message": "Default dataset restored successfully.",
                "validation": validation,
                "summary": analytics["summary"],
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to restore default dataset: {exc}"}), 500


# Bootstrap on import so `flask run` or `python app.py` both work cleanly
bootstrap_application()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
