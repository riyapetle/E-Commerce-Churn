"""Preprocessing, schema validation, risk categorization, and retention guidance."""

import numpy as np
import pandas as pd

import config


def validate_dataset(df):
    """Validate an uploaded DataFrame against the expected 25-column schema."""
    actual_cols = df.columns.tolist()
    expected_cols = config.EXPECTED_DATASET_COLUMNS

    missing_cols = [c for c in expected_cols if c not in actual_cols]
    extra_cols = [c for c in actual_cols if c not in expected_cols]

    errors = []
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")

    if len(df) == 0:
        errors.append("Uploaded CSV contains 0 rows.")

    if config.TARGET_COLUMN in df.columns:
        non_null_target = df[config.TARGET_COLUMN].dropna()
        invalid_targets = set(non_null_target.unique().tolist()) - {0, 1, 0.0, 1.0}
        if invalid_targets:
            errors.append(
                f"Target column 'Churned' contains invalid values: {sorted(map(str, invalid_targets))}. Expected 0 or 1."
            )

    # Numeric column type verification
    non_numeric_errors = []
    for col in config.NUMERIC_INPUT_COLUMNS + ["Lifetime_Value"]:
        if col in df.columns:
            coerced = pd.to_numeric(df[col], errors="coerce")
            original_non_null = df[col].notna().sum()
            coerced_non_null = coerced.notna().sum()
            if coerced_non_null < original_non_null:
                non_numeric_errors.append(col)
    if non_numeric_errors:
        errors.append(
            f"Columns contain non-numeric values: {', '.join(non_numeric_errors)}"
        )

    missing_summary = {
        col: int(df[col].isna().sum()) for col in df.columns if int(df[col].isna().sum()) > 0
    }
    duplicate_count = int(df.duplicated().sum())

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "duplicate_count": duplicate_count,
        "missing_summary": missing_summary,
        "total_missing_cells": int(df.isna().sum().sum()),
    }


def parse_and_validate_customer_input(payload):
    """Validate and coerce customer input dictionary from the prediction/segment forms."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    cleaned = {}
    errors = []

    for col in config.NUMERIC_INPUT_COLUMNS:
        raw_val = payload.get(col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"'{col}' is required.")
            continue
        try:
            val = float(raw_val)
            if not np.isfinite(val):
                errors.append(f"'{col}' must be a finite number.")
                continue
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a valid number.")
            continue

        # Sensible range checks aligned with realistic customer inputs
        if col == "Age" and (val < 13 or val > 120):
            errors.append("'Age' must be between 13 and 120.")
        elif col in (
            "Membership_Years",
            "Login_Frequency",
            "Session_Duration_Avg",
            "Pages_Per_Session",
            "Wishlist_Items",
            "Total_Purchases",
            "Average_Order_Value",
            "Days_Since_Last_Purchase",
            "Customer_Service_Calls",
            "Product_Reviews_Written",
            "Credit_Balance",
        ) and val < 0:
            errors.append(f"'{col}' cannot be negative.")
        elif col in (
            "Cart_Abandonment_Rate",
            "Discount_Usage_Rate",
            "Returns_Rate",
            "Email_Open_Rate",
            "Social_Media_Engagement_Score",
            "Mobile_App_Usage",
        ) and (val < 0 or val > 100):
            errors.append(f"'{col}' must be between 0 and 100.")
        elif col == "Payment_Method_Diversity" and (val < 1 or val > 10):
            errors.append("'Payment_Method_Diversity' must be between 1 and 10.")

        cleaned[col] = val

    for col in config.CATEGORICAL_COLUMNS:
        raw_val = payload.get(col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"'{col}' is required.")
            continue
        cleaned[col] = str(raw_val).strip()

    if errors:
        raise ValueError(" ".join(errors))

    return cleaned


def preprocess_for_prediction(input_data, artifacts, scaler):
    """Apply exact training preprocessing (median/mode fill, one-hot align, StandardScaler)."""
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    else:
        df = input_data.copy()

    raw_cols = artifacts["raw_feature_columns"]
    df = df.reindex(columns=raw_cols)

    for col in artifacts["num_cols"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
            artifacts["num_medians"][col]
        )

    for col in artifacts["cat_cols"]:
        df[col] = df[col].fillna(artifacts["cat_modes"][col]).astype(str)

    # Use drop_first=False then reindex to exact training encoded_columns
    # so single-row inputs retain the exact dummy layout of pd.get_dummies(drop_first=True)
    df_encoded = pd.get_dummies(df, drop_first=False)
    df_encoded = df_encoded.reindex(columns=artifacts["encoded_columns"], fill_value=0)

    return scaler.transform(df_encoded)


def preprocess_for_clustering(input_data, artifacts, cluster_scaler):
    """Apply exact clustering preprocessing (numeric features without Churned/Lifetime_Value)."""
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    else:
        df = input_data.copy()

    cluster_cols = artifacts["cluster_num_columns"]
    df = df.reindex(columns=cluster_cols)

    for col in cluster_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
            artifacts["cluster_num_medians"][col]
        )

    return cluster_scaler.transform(df)


def classify_risk(churn_probability):
    """Map churn probability [0, 1] to clear risk level and UI badge styling."""
    if churn_probability >= 0.70:
        return {
            "level": "High Risk",
            "color": "danger",
            "description": "Immediate retention intervention recommended.",
        }
    if churn_probability >= 0.40:
        return {
            "level": "Medium Risk",
            "color": "warning",
            "description": "Proactive engagement recommended to prevent disengagement.",
        }
    return {
        "level": "Low Risk",
        "color": "success",
        "description": "Customer shows healthy engagement and retention signals.",
    }


def generate_retention_suggestions(customer, churn_prob, cluster_id):
    """Generate tailored retention actions based on customer behaviour metrics."""
    suggestions = []

    if customer.get("Cart_Abandonment_Rate", 0) >= 60:
        suggestions.append(
            {
                "title": "Recover Abandoned Carts",
                "detail": (
                    f"Cart abandonment is elevated at {customer['Cart_Abandonment_Rate']:.1f}%. "
                    "Trigger a timed 24-hour cart recovery email with a free-shipping or 10% checkout incentive."
                ),
                "priority": "High",
            }
        )

    if customer.get("Days_Since_Last_Purchase", 0) >= 35:
        suggestions.append(
            {
                "title": "Win-Back Re-engagement Campaign",
                "detail": (
                    f"{int(customer['Days_Since_Last_Purchase'])} days since last purchase. "
                    "Send personalized product recommendations based on wishlist and past order categories."
                ),
                "priority": "High",
            }
        )

    if customer.get("Customer_Service_Calls", 0) >= 6:
        suggestions.append(
            {
                "title": "Proactive Support Follow-Up",
                "detail": (
                    f"High support contact volume ({int(customer['Customer_Service_Calls'])} calls). "
                    "Assign priority concierge resolution and offer a goodwill service credit."
                ),
                "priority": "High",
            }
        )

    if customer.get("Login_Frequency", 0) <= 8:
        suggestions.append(
            {
                "title": "Boost Platform Habit & App Engagement",
                "detail": (
                    f"Low login frequency ({customer['Login_Frequency']:.1f}/month). "
                    "Enable mobile app push notifications for flash deals and loyalty point milestones."
                ),
                "priority": "Medium",
            }
        )

    if customer.get("Returns_Rate", 0) >= 15:
        suggestions.append(
            {
                "title": "Address Product Fit & Return Friction",
                "detail": (
                    f"Returns rate is {customer['Returns_Rate']:.1f}%. "
                    "Provide AI size/fit guidance and instant exchange credits to preserve order value."
                ),
                "priority": "Medium",
            }
        )

    if customer.get("Email_Open_Rate", 0) < 15:
        suggestions.append(
            {
                "title": "Switch Communication Channel",
                "detail": (
                    f"Email open rate is low ({customer['Email_Open_Rate']:.1f}%). "
                    "Shift outreach to SMS/WhatsApp or in-app alerts instead of email blasts."
                ),
                "priority": "Medium",
            }
        )

    if not suggestions:
        if churn_prob >= 0.5:
            suggestions.append(
                {
                    "title": "Targeted Loyalty Retention Offer",
                    "detail": (
                        f"Model predicts churn risk ({churn_prob * 100:.1f}%) for Cluster {cluster_id}. "
                        "Offer an exclusive VIP tier perk or bonus credit balance."
                    ),
                    "priority": "Medium",
                }
            )
        else:
            suggestions.append(
                {
                    "title": "Maintain Loyalty & Cross-Sell",
                    "detail": (
                        f"Customer belongs to Cluster {cluster_id} with healthy retention signals. "
                        "Reward loyalty with early access to new arrivals and referral bonuses."
                    ),
                    "priority": "Low",
                }
            )

    return suggestions[:5]
