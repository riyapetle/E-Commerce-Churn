"""Analytics, cluster profiling, PCA sampling, and CSV report generation."""

import io

import numpy as np
import pandas as pd

import config


def _infer_cluster_persona(row):
    """Derive a descriptive persona label dynamically from cluster metrics."""
    login = row["avg_login_frequency"]
    abandon = row["avg_cart_abandonment"]
    churn = row["churn_rate"]
    if churn >= 30 or abandon >= 60:
        return {
            "name": "At-Risk High Abandoners",
            "badge": "danger",
            "summary": "Low login cadence, high cart abandonment, and elevated churn propensity.",
        }
    if login >= 18 and abandon <= 45:
        return {
            "name": "Loyal Power Shoppers",
            "badge": "success",
            "summary": "High login frequency, strong purchase volume, and lowest churn rate.",
        }
    return {
        "name": "Steady Value Buyers",
        "badge": "primary",
        "summary": "Balanced engagement, strong average order value, and moderate churn risk.",
    }


def compute_dashboard_and_analytics(registry):
    """Compute genuine dataset statistics, cluster summaries, and chart series."""
    cached = registry.get_cached_analytics()
    if cached is not None:
        return cached

    df = registry.get_dataset()
    artifacts = registry.artifacts

    total_customers = int(len(df))
    churned_customers = int((df[config.TARGET_COLUMN] == 1).sum())
    active_customers = int((df[config.TARGET_COLUMN] == 0).sum())
    churn_rate = round((churned_customers / total_customers) * 100, 2) if total_customers else 0.0

    # Activity comparison: Active vs Churned
    active_df = df[df[config.TARGET_COLUMN] == 0]
    churned_df = df[df[config.TARGET_COLUMN] == 1]

    activity_comparison = {
        "labels": [
            "Login Frequency",
            "Session Duration (min)",
            "Pages / Session",
            "Total Purchases",
            "Email Open Rate (%)",
            "Mobile App Usage",
        ],
        "active": [
            round(float(active_df["Login_Frequency"].mean()), 2),
            round(float(active_df["Session_Duration_Avg"].mean()), 2),
            round(float(active_df["Pages_Per_Session"].mean()), 2),
            round(float(active_df["Total_Purchases"].mean()), 2),
            round(float(active_df["Email_Open_Rate"].mean()), 2),
            round(float(active_df["Mobile_App_Usage"].mean()), 2),
        ],
        "churned": [
            round(float(churned_df["Login_Frequency"].mean()), 2),
            round(float(churned_df["Session_Duration_Avg"].mean()), 2),
            round(float(churned_df["Pages_Per_Session"].mean()), 2),
            round(float(churned_df["Total_Purchases"].mean()), 2),
            round(float(churned_df["Email_Open_Rate"].mean()), 2),
            round(float(churned_df["Mobile_App_Usage"].mean()), 2),
        ],
    }

    # Cart abandonment overview across bands
    abandon_bins = [0, 25, 50, 75, 200]
    abandon_labels = ["0-25% (Low)", "25-50% (Moderate)", "50-75% (High)", "75%+ (Critical)"]
    df_tmp = df[["Cart_Abandonment_Rate", config.TARGET_COLUMN]].copy()
    df_tmp["band"] = pd.cut(
        df_tmp["Cart_Abandonment_Rate"], bins=abandon_bins, labels=abandon_labels, include_lowest=True
    )
    band_stats = (
        df_tmp.groupby("band", observed=False)
        .agg(
            total=("Cart_Abandonment_Rate", "count"),
            churned=(config.TARGET_COLUMN, "sum"),
            churn_rate=(config.TARGET_COLUMN, lambda s: float(s.mean() * 100) if len(s) else 0.0),
        )
        .reset_index()
    )
    cart_abandonment_overview = {
        "labels": [str(x) for x in band_stats["band"].tolist()],
        "counts": [int(x) for x in band_stats["total"].tolist()],
        "churn_rates": [round(float(x), 2) for x in band_stats["churn_rate"].tolist()],
        "overall_avg": round(float(df["Cart_Abandonment_Rate"].mean()), 2),
        "churned_avg": round(float(churned_df["Cart_Abandonment_Rate"].mean()), 2),
        "active_avg": round(float(active_df["Cart_Abandonment_Rate"].mean()), 2),
    }

    # Age distribution (20 bins as in notebook)
    age_clean = df["Age"].dropna()
    age_counts, age_edges = np.histogram(age_clean.clip(lower=10, upper=90), bins=16)
    age_distribution = {
        "labels": [f"{int(age_edges[i])}-{int(age_edges[i+1])}" for i in range(len(age_counts))],
        "counts": [int(c) for c in age_counts],
    }

    # Country breakdown
    country_stats = (
        df.groupby("Country")
        .agg(
            customers=(config.TARGET_COLUMN, "count"),
            churn_rate=(config.TARGET_COLUMN, lambda s: float(s.mean() * 100)),
        )
        .reset_index()
        .sort_values("customers", ascending=False)
    )
    country_breakdown = {
        "labels": country_stats["Country"].tolist(),
        "customers": [int(x) for x in country_stats["customers"].tolist()],
        "churn_rates": [round(float(x), 2) for x in country_stats["churn_rate"].tolist()],
    }

    # Signup quarter churn breakdown
    quarter_stats = (
        df.groupby("Signup_Quarter")
        .agg(
            customers=(config.TARGET_COLUMN, "count"),
            churn_rate=(config.TARGET_COLUMN, lambda s: float(s.mean() * 100)),
        )
        .reindex(["Q1", "Q2", "Q3", "Q4"])
        .dropna()
    )
    quarter_breakdown = {
        "labels": quarter_stats.index.tolist(),
        "customers": [int(x) for x in quarter_stats["customers"].tolist()],
        "churn_rates": [round(float(x), 2) for x in quarter_stats["churn_rate"].tolist()],
    }

    # Recent customer activity snapshot (latest 8 rows + overall averages)
    recent_customers = (
        df[
            [
                "Age",
                "Gender",
                "Country",
                "City",
                "Login_Frequency",
                "Total_Purchases",
                "Average_Order_Value",
                "Cart_Abandonment_Rate",
                "Days_Since_Last_Purchase",
                "Churned",
                "Cluster",
            ]
        ]
        .head(8)
        .fillna(0)
        .to_dict(orient="records")
    )

    # Cluster profiles across all rows
    cluster_rows = []
    for cluster_id in sorted(df["Cluster"].unique().tolist()):
        sub = df[df["Cluster"] == cluster_id]
        row_data = {
            "cluster_id": int(cluster_id),
            "customer_count": int(len(sub)),
            "share_pct": round((len(sub) / total_customers) * 100, 2) if total_customers else 0.0,
            "avg_age": round(float(sub["Age"].mean()), 2),
            "avg_login_frequency": round(float(sub["Login_Frequency"].mean()), 2),
            "avg_total_purchases": round(float(sub["Total_Purchases"].mean()), 2),
            "avg_order_value": round(float(sub["Average_Order_Value"].mean()), 2),
            "avg_cart_abandonment": round(float(sub["Cart_Abandonment_Rate"].mean()), 2),
            "avg_days_since_last_purchase": round(
                float(sub["Days_Since_Last_Purchase"].mean()), 2
            ),
            "churn_rate": round(float(sub[config.TARGET_COLUMN].mean() * 100), 2),
        }
        row_data["persona"] = _infer_cluster_persona(row_data)
        cluster_rows.append(row_data)

    # Stratified sample for responsive 2D PCA scatter visualization (up to 1,500 points)
    pca_points = {0: [], 1: [], 2: []}
    sample_per_cluster = 500
    for cid in [0, 1, 2]:
        sub = df[df["Cluster"] == cid]
        if len(sub) > sample_per_cluster:
            sub = sub.sample(n=sample_per_cluster, random_state=42)
        for _, r in sub.iterrows():
            pca_points[cid].append(
                {
                    "x": round(float(r["PCA_1"]), 3),
                    "y": round(float(r["PCA_2"]), 3),
                    "purchases": round(float(r["Total_Purchases"]), 1),
                    "abandonment": round(float(r["Cart_Abandonment_Rate"]), 1),
                    "churned": int(r[config.TARGET_COLUMN]),
                }
            )

    result = {
        "summary": {
            "total_customers": total_customers,
            "churned_customers": churned_customers,
            "active_customers": active_customers,
            "churn_rate": churn_rate,
            "avg_order_value": round(float(df["Average_Order_Value"].mean()), 2),
            "avg_cart_abandonment": round(float(df["Cart_Abandonment_Rate"].mean()), 2),
            "avg_login_frequency": round(float(df["Login_Frequency"].mean()), 2),
            "avg_purchases": round(float(df["Total_Purchases"].mean()), 2),
        },
        "churn_distribution": {
            "labels": ["Active (Not Churned)", "Churned"],
            "counts": [active_customers, churned_customers],
        },
        "activity_comparison": activity_comparison,
        "cart_abandonment_overview": cart_abandonment_overview,
        "age_distribution": age_distribution,
        "country_breakdown": country_breakdown,
        "quarter_breakdown": quarter_breakdown,
        "recent_customers": recent_customers,
        "clusters": cluster_rows,
        "pca": {
            "explained_variance": [
                round(v * 100, 2) for v in artifacts["pca_explained_variance"]
            ],
            "points_by_cluster": pca_points,
        },
    }

    registry.set_cached_analytics(result)
    return result


def build_csv_report(report_type, registry, db_module):
    """Generate downloadable CSV string for reports on Analytics & Reports page."""
    analytics = compute_dashboard_and_analytics(registry)
    metrics = registry.artifacts["evaluation_metrics"]
    output = io.StringIO()

    if report_type == "clusters":
        rows = []
        for c in analytics["clusters"]:
            rows.append(
                {
                    "Cluster": f"Cluster {c['cluster_id']}",
                    "Segment_Profile": c["persona"]["name"],
                    "Customer_Count": c["customer_count"],
                    "Share_Percent": c["share_pct"],
                    "Avg_Age": c["avg_age"],
                    "Avg_Login_Frequency": c["avg_login_frequency"],
                    "Avg_Total_Purchases": c["avg_total_purchases"],
                    "Avg_Order_Value": c["avg_order_value"],
                    "Avg_Cart_Abandonment_Rate": c["avg_cart_abandonment"],
                    "Avg_Days_Since_Last_Purchase": c["avg_days_since_last_purchase"],
                    "Churn_Rate_Percent": c["churn_rate"],
                }
            )
        pd.DataFrame(rows).to_csv(output, index=False)
        return output.getvalue(), "cluster_segmentation_report.csv"

    if report_type == "model_metrics":
        tm = metrics["test_metrics"]
        tr = metrics["train_metrics"]
        rows = [
            {"Split": "Train", **tr},
            {"Split": "Test", **tm},
        ]
        pd.DataFrame(rows).to_csv(output, index=False)
        return output.getvalue(), "model_evaluation_metrics.csv"

    if report_type == "feature_importance":
        pd.DataFrame(metrics["feature_importance"]["by_feature"]).to_csv(
            output, index=False
        )
        return output.getvalue(), "feature_importance_report.csv"

    if report_type == "predictions":
        preds = db_module.get_recent_predictions(limit=500)
        columns = [
            "Prediction_ID",
            "Timestamp",
            "Predicted_Churn",
            "Churn_Probability_Pct",
            "Risk_Level",
            "Assigned_Cluster",
            "Age",
            "Country",
            "Total_Purchases",
            "Average_Order_Value",
            "Cart_Abandonment_Rate",
        ]
        rows = []
        for p in preds:
            inp = p["customer_inputs"]
            rows.append(
                {
                    "Prediction_ID": p["id"],
                    "Timestamp": p["created_at"],
                    "Predicted_Churn": "Churn" if p["predicted_churn"] == 1 else "Not Churn",
                    "Churn_Probability_Pct": round(p["churn_probability"] * 100, 2),
                    "Risk_Level": p["risk_level"],
                    "Assigned_Cluster": f"Cluster {p['assigned_cluster']}",
                    "Age": inp.get("Age"),
                    "Country": inp.get("Country"),
                    "Total_Purchases": inp.get("Total_Purchases"),
                    "Average_Order_Value": inp.get("Average_Order_Value"),
                    "Cart_Abandonment_Rate": inp.get("Cart_Abandonment_Rate"),
                }
            )
        pd.DataFrame(rows, columns=columns).to_csv(output, index=False)
        return output.getvalue(), "prediction_history_report.csv"

    # Default: high-risk customer sample from active dataset
    df = registry.get_dataset()
    high_risk = df[df[config.TARGET_COLUMN] == 1].head(1000)
    high_risk.to_csv(output, index=False)
    return output.getvalue(), "churned_customers_report.csv"
