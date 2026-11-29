"""Streamlit Cloud entrypoint for the AI-Powered E-Commerce Customer Churn & Segmentation System."""

import os
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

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

st.set_page_config(
    page_title="ChurnPulse AI — E-Commerce Churn & Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading ML models and 50,000-row dataset...")
def init_backend():
    """Bootstrap models, SQLite database, and initial customer records once."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.DATABASE_DIR, exist_ok=True)

    registry.load_models()
    db.init_db()
    db.sync_model_info(registry.artifacts["evaluation_metrics"])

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

    return True


init_backend()

# Custom subtle card styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(37, 99, 235, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar navigation
with st.sidebar:
    st.markdown("## 📊 ChurnPulse AI")
    st.caption("B.Tech AIML Capstone Project")
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Customer Behaviour",
            "Churn Prediction",
            "Customer Segmentation",
            "Analytics & Reports",
            "Dataset Management",
            "About Project",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    health = registry.health_status()
    st.success("ML Ready (RF + K-Means)" if health["models_loaded"] else "Models Missing")
    st.caption(f"Dataset: `{health['active_dataset_path']}`")


analytics_data = compute_dashboard_and_analytics(registry)
metrics_data = registry.artifacts["evaluation_metrics"]


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.title("Executive Overview Dashboard")
    st.caption("Live KPIs, churn dynamics, and recent behaviour from your active dataset")

    s = analytics_data["summary"]
    test_acc = round(metrics_data["test_metrics"]["accuracy"] * 100, 2)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{s['total_customers']:,}")
    c2.metric("Churned Customers", f"{s['churned_customers']:,}")
    c3.metric("Active Customers", f"{s['active_customers']:,}")
    c4.metric("Overall Churn Rate", f"{s['churn_rate']}%", delta=f"RF Accuracy: {test_acc}%", delta_color="off")

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.subheader("Churn Distribution")
        cd = analytics_data["churn_distribution"]
        churn_df = pd.DataFrame({"Status": cd["labels"], "Customers": cd["counts"]})
        chart_donut = (
            alt.Chart(churn_df)
            .mark_arc(innerRadius=55)
            .encode(
                theta=alt.Theta("Customers:Q"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(range=["#10b981", "#ef4444"]),
                ),
                tooltip=["Status", "Customers"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_donut, use_container_width=True)

    with col_right:
        st.subheader("Customer Activity Comparison (Active vs Churned)")
        act = analytics_data["activity_comparison"]
        act_df = pd.DataFrame(
            {
                "Metric": act["labels"] * 2,
                "Group": ["Active"] * len(act["labels"]) + ["Churned"] * len(act["labels"]),
                "Average": act["active"] + act["churned"],
            }
        )
        chart_act = (
            alt.Chart(act_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Metric:N", axis=alt.Axis(labelAngle=-20)),
                y=alt.Y("Average:Q"),
                color=alt.Color("Group:N", scale=alt.Scale(range=["#2563eb", "#ef4444"])),
                xOffset="Group:N",
                tooltip=["Metric", "Group", "Average"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart_act, use_container_width=True)

    col_ab, col_rec = st.columns([1, 1.3])
    with col_ab:
        st.subheader("Cart Abandonment Overview")
        ab = analytics_data["cart_abandonment_overview"]
        ab_df = pd.DataFrame(
            {
                "Band": ab["labels"],
                "Customers": ab["counts"],
                "Churn Rate (%)": ab["churn_rates"],
            }
        )
        st.caption(f"Overall Avg Cart Abandonment: **{ab['overall_avg']}%**")
        chart_ab = (
            alt.Chart(ab_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563eb")
            .encode(
                x=alt.X("Band:N", sort=None),
                y=alt.Y("Churn Rate (%):Q"),
                tooltip=["Band", "Customers", "Churn Rate (%)"],
            )
            .properties(height=280)
        )
        st.altair_chart(chart_ab, use_container_width=True)

    with col_rec:
        st.subheader("Recent Customer Activity Snapshot")
        rec_df = pd.DataFrame(analytics_data["recent_customers"])
        st.dataframe(rec_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: CUSTOMER BEHAVIOUR
# ---------------------------------------------------------------------------
elif page == "Customer Behaviour":
    st.title("Customer Behaviour Explorer")
    st.caption("Search, filter, and inspect demographic and purchase metrics from SQLite")

    f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1])
    search_term = f1.text_input("Search (Country, City, ID)", "")
    country_val = f2.selectbox("Country", [""] + sorted(config.COUNTRY_CITIES.keys()))
    gender_val = f3.selectbox("Gender", [""] + config.GENDERS)
    churn_val = f4.selectbox("Churn Status", ["", "0", "1"], format_func=lambda x: {"": "All", "0": "Active (0)", "1": "Churned (1)"}[x])
    cluster_val = f5.selectbox("Cluster", ["", "0", "1", "2"], format_func=lambda x: "All" if x == "" else f"Cluster {x}")

    s1, s2, s3 = st.columns([2, 1, 1])
    sort_by = s1.selectbox(
        "Sort By",
        ["id", "Total_Purchases", "Average_Order_Value", "Cart_Abandonment_Rate", "Days_Since_Last_Purchase", "Login_Frequency", "Returns_Rate"],
    )
    sort_dir = s2.selectbox("Order", ["asc", "desc"])
    page_num = int(s3.number_input("Page", min_value=1, value=1, step=1))

    res = db.query_customers(
        page=page_num,
        per_page=20,
        search=search_term.strip(),
        country=country_val,
        gender=gender_val,
        churned=churn_val,
        cluster=cluster_val,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )
    st.caption(f"Showing {len(res['items'])} of {res['total']:,} matching customers (Page {res['page']} of {res['total_pages']})")
    st.dataframe(pd.DataFrame(res["items"]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3: CHURN PREDICTION
# ---------------------------------------------------------------------------
elif page == "Churn Prediction":
    st.title("AI Customer Churn Prediction")
    st.caption("Real-time inference using the trained Random Forest classifier and K-Means segmentation model")

    PRESETS = {
        "loyal": {
            "Age": 35, "Gender": "Female", "Country": "India", "City": "Delhi",
            "Membership_Years": 4.5, "Login_Frequency": 26.0, "Session_Duration_Avg": 44.0,
            "Pages_Per_Session": 13.5, "Cart_Abandonment_Rate": 18.0, "Wishlist_Items": 8,
            "Total_Purchases": 28, "Average_Order_Value": 145.0, "Days_Since_Last_Purchase": 6,
            "Discount_Usage_Rate": 28.0, "Returns_Rate": 2.5, "Email_Open_Rate": 52.0,
            "Customer_Service_Calls": 1, "Product_Reviews_Written": 9,
            "Social_Media_Engagement_Score": 72.0, "Mobile_App_Usage": 48.0,
            "Payment_Method_Diversity": 4, "Credit_Balance": 4200.0, "Signup_Quarter": "Q1",
        },
        "risk": {
            "Age": 46, "Gender": "Male", "Country": "USA", "City": "New York",
            "Membership_Years": 0.8, "Login_Frequency": 3.0, "Session_Duration_Avg": 9.5,
            "Pages_Per_Session": 2.1, "Cart_Abandonment_Rate": 84.5, "Wishlist_Items": 1,
            "Total_Purchases": 2, "Average_Order_Value": 78.0, "Days_Since_Last_Purchase": 95,
            "Discount_Usage_Rate": 65.0, "Returns_Rate": 26.0, "Email_Open_Rate": 4.5,
            "Customer_Service_Calls": 10, "Product_Reviews_Written": 0,
            "Social_Media_Engagement_Score": 8.0, "Mobile_App_Usage": 4.0,
            "Payment_Method_Diversity": 1, "Credit_Balance": 120.0, "Signup_Quarter": "Q4",
        },
    }

    if "pred_defaults" not in st.session_state:
        st.session_state.pred_defaults = {
            "Age": 38, "Gender": "Female", "Country": "USA", "City": "New York",
            "Membership_Years": 2.5, "Login_Frequency": 12.0, "Session_Duration_Avg": 26.8,
            "Pages_Per_Session": 8.4, "Cart_Abandonment_Rate": 58.1, "Wishlist_Items": 4,
            "Total_Purchases": 12, "Average_Order_Value": 112.97, "Days_Since_Last_Purchase": 21,
            "Discount_Usage_Rate": 40.2, "Returns_Rate": 5.4, "Email_Open_Rate": 19.7,
            "Customer_Service_Calls": 5, "Product_Reviews_Written": 2,
            "Social_Media_Engagement_Score": 27.6, "Mobile_App_Usage": 18.6,
            "Payment_Method_Diversity": 2, "Credit_Balance": 1896.0, "Signup_Quarter": "Q1",
        }

    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Load Loyal Sample"):
        st.session_state.pred_defaults = dict(PRESETS["loyal"])
        st.rerun()
    if b2.button("Load At-Risk Sample"):
        st.session_state.pred_defaults = dict(PRESETS["risk"])
        st.rerun()

    d = st.session_state.pred_defaults
    countries_list = sorted(config.COUNTRY_CITIES.keys())
    selected_country = st.selectbox(
        "Country",
        countries_list,
        index=countries_list.index(d["Country"]) if d["Country"] in countries_list else 0,
    )
    cities_for_country = config.COUNTRY_CITIES[selected_country]

    with st.form("churn_predict_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=13, max_value=120, value=int(d["Age"]))
        gender = c2.selectbox("Gender", config.GENDERS, index=config.GENDERS.index(d["Gender"]))
        city = c3.selectbox(
            "City",
            cities_for_country,
            index=cities_for_country.index(d["City"]) if d["City"] in cities_for_country else 0,
        )

        c4, c5, c6 = st.columns(3)
        signup_q = c4.selectbox("Signup Quarter", config.SIGNUP_QUARTERS, index=config.SIGNUP_QUARTERS.index(d["Signup_Quarter"]))
        mem_years = c5.number_input("Membership Years", min_value=0.0, value=float(d["Membership_Years"]), step=0.1)
        login_freq = c6.number_input("Login Frequency", min_value=0.0, value=float(d["Login_Frequency"]), step=0.5)

        c7, c8, c9 = st.columns(3)
        sess_dur = c7.number_input("Session Duration Avg (min)", min_value=0.0, value=float(d["Session_Duration_Avg"]), step=0.5)
        pages_sess = c8.number_input("Pages Per Session", min_value=0.0, value=float(d["Pages_Per_Session"]), step=0.1)
        cart_aband = c9.number_input("Cart Abandonment Rate (%)", min_value=0.0, max_value=100.0, value=float(d["Cart_Abandonment_Rate"]), step=0.5)

        c10, c11, c12 = st.columns(3)
        wishlist = c10.number_input("Wishlist Items", min_value=0, value=int(d["Wishlist_Items"]))
        purchases = c11.number_input("Total Purchases", min_value=0, value=int(d["Total_Purchases"]))
        aov = c12.number_input("Average Order Value ($)", min_value=0.0, value=float(d["Average_Order_Value"]), step=1.0)

        c13, c14, c15 = st.columns(3)
        days_last = c13.number_input("Days Since Last Purchase", min_value=0, value=int(d["Days_Since_Last_Purchase"]))
        disc_rate = c14.number_input("Discount Usage Rate (%)", min_value=0.0, max_value=100.0, value=float(d["Discount_Usage_Rate"]), step=0.5)
        ret_rate = c15.number_input("Returns Rate (%)", min_value=0.0, max_value=100.0, value=float(d["Returns_Rate"]), step=0.5)

        c16, c17, c18 = st.columns(3)
        email_open = c16.number_input("Email Open Rate (%)", min_value=0.0, max_value=100.0, value=float(d["Email_Open_Rate"]), step=0.5)
        svc_calls = c17.number_input("Customer Service Calls", min_value=0, value=int(d["Customer_Service_Calls"]))
        reviews = c18.number_input("Product Reviews Written", min_value=0, value=int(d["Product_Reviews_Written"]))

        c19, c20, c21 = st.columns(3)
        social_score = c19.number_input("Social Media Engagement Score", min_value=0.0, max_value=100.0, value=float(d["Social_Media_Engagement_Score"]), step=0.5)
        mobile_usage = c20.number_input("Mobile App Usage (0-100)", min_value=0.0, max_value=100.0, value=float(d["Mobile_App_Usage"]), step=0.5)
        pay_div = c21.number_input("Payment Method Diversity", min_value=1, max_value=10, value=int(d["Payment_Method_Diversity"]))

        credit_bal = st.number_input("Credit Balance ($)", min_value=0.0, value=float(d["Credit_Balance"]), step=10.0)
        submitted = st.form_submit_button("PREDICT CHURN", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "Age": age, "Gender": gender, "Country": selected_country, "City": city,
            "Membership_Years": mem_years, "Login_Frequency": login_freq,
            "Session_Duration_Avg": sess_dur, "Pages_Per_Session": pages_sess,
            "Cart_Abandonment_Rate": cart_aband, "Wishlist_Items": wishlist,
            "Total_Purchases": purchases, "Average_Order_Value": aov,
            "Days_Since_Last_Purchase": days_last, "Discount_Usage_Rate": disc_rate,
            "Returns_Rate": ret_rate, "Email_Open_Rate": email_open,
            "Customer_Service_Calls": svc_calls, "Product_Reviews_Written": reviews,
            "Social_Media_Engagement_Score": social_score, "Mobile_App_Usage": mobile_usage,
            "Payment_Method_Diversity": pay_div, "Credit_Balance": credit_bal,
            "Signup_Quarter": signup_q,
        }
        try:
            cleaned = parse_and_validate_customer_input(payload)
            X_scaled = preprocess_for_prediction(cleaned, registry.artifacts, registry.scaler)
            pred_class = int(registry.churn_model.predict(X_scaled)[0])
            proba = float(registry.churn_model.predict_proba(X_scaled)[0][1])

            cluster_scaled = preprocess_for_clustering(cleaned, registry.artifacts, registry.cluster_scaler)
            assigned_cluster = int(registry.kmeans_model.predict(cluster_scaled)[0])

            risk = classify_risk(proba)
            suggestions = generate_retention_suggestions(cleaned, proba, assigned_cluster)
            pred_id, _ = db.save_prediction(cleaned, pred_class, proba, risk["level"], assigned_cluster, suggestions)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Prediction", "Churn" if pred_class == 1 else "Not Churn")
            r2.metric("Churn Probability", f"{proba * 100:.2f}%")
            r3.metric("Risk Level", risk["level"])
            r4.metric("K-Means Segment", f"Cluster {assigned_cluster}")

            st.progress(min(1.0, max(0.0, proba)))
            st.info(f"Prediction #{pred_id} saved to SQLite. {risk['description']}")

            st.subheader("Suggested Retention Actions")
            for item in suggestions:
                st.markdown(f"- **[{item['priority']}] {item['title']}**: {item['detail']}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.subheader("Recent Prediction History (SQLite)")
    history_rows = db.get_recent_predictions(limit=10)
    if history_rows:
        hist_df = pd.DataFrame(
            [
                {
                    "ID": h["id"],
                    "Prediction": "Churn" if h["predicted_churn"] == 1 else "Not Churn",
                    "Probability (%)": round(h["churn_probability"] * 100, 2),
                    "Risk": h["risk_level"],
                    "Cluster": f"Cluster {h['assigned_cluster']}",
                    "Timestamp": h["created_at"][:19].replace("T", " "),
                }
                for h in history_rows
            ]
        )
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No predictions recorded yet.")


# ---------------------------------------------------------------------------
# PAGE 4: CUSTOMER SEGMENTATION
# ---------------------------------------------------------------------------
elif page == "Customer Segmentation":
    st.title("Intelligent Customer Segmentation (K-Means + PCA)")
    st.caption("Unsupervised clustering into 3 behavioural segments using StandardScaler and KMeans(n_clusters=3)")

    cols = st.columns(3)
    for idx, cl in enumerate(analytics_data["clusters"]):
        with cols[idx]:
            st.subheader(f"Cluster {cl['cluster_id']}: {cl['persona']['name']}")
            st.caption(cl["persona"]["summary"])
            st.metric("Customers", f"{cl['customer_count']:,} ({cl['share_pct']}%)")
            st.metric("Churn Rate", f"{cl['churn_rate']}%")
            st.write(f"- **Avg Purchases:** {cl['avg_total_purchases']}")
            st.write(f"- **Avg Order Value:** ${cl['avg_order_value']}")
            st.write(f"- **Avg Cart Abandonment:** {cl['avg_cart_abandonment']}%")
            st.write(f"- **Avg Login Frequency:** {cl['avg_login_frequency']}")

    ev = analytics_data["pca"]["explained_variance"]
    st.subheader(f"2D PCA Cluster Visualization (Explained Variance: PC1 = {ev[0]}%, PC2 = {ev[1]}%)")

    pca_rows = []
    for cid, pts in analytics_data["pca"]["points_by_cluster"].items():
        for p in pts:
            pca_rows.append(
                {
                    "PC1": p["x"],
                    "PC2": p["y"],
                    "Cluster": f"Cluster {cid}",
                    "Purchases": p["purchases"],
                    "Abandonment (%)": p["abandonment"],
                }
            )
    pca_df = pd.DataFrame(pca_rows)
    scatter = (
        alt.Chart(pca_df)
        .mark_circle(size=45, opacity=0.65)
        .encode(
            x=alt.X("PC1:Q", title="Principal Component 1"),
            y=alt.Y("PC2:Q", title="Principal Component 2"),
            color=alt.Color("Cluster:N", scale=alt.Scale(range=["#2563eb", "#10b981", "#ef4444"])),
            tooltip=["Cluster", "PC1", "PC2", "Purchases", "Abandonment (%)"],
        )
        .properties(height=420)
        .interactive()
    )
    st.altair_chart(scatter, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 5: ANALYTICS & REPORTS
# ---------------------------------------------------------------------------
elif page == "Analytics & Reports":
    st.title("Analytics & Genuine Model Evaluation")
    st.caption("Actual test-set classification metrics, ROC curve, confusion matrix, feature importances & CSV exports")

    tm = metrics_data["test_metrics"]
    tr = metrics_data["train_metrics"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Accuracy", f"{tm['accuracy'] * 100:.2f}%", delta=f"Train: {tr['accuracy'] * 100:.2f}%", delta_color="off")
    m2.metric("Precision (Churn)", f"{tm['precision'] * 100:.2f}%")
    m3.metric("Recall (Churn)", f"{tm['recall'] * 100:.2f}%")
    m4.metric("F1-Score (Churn)", f"{tm['f1_score'] * 100:.2f}%")
    m5.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")

    st.subheader("Export CSV Reports")
    d1, d2, d3, d4, d5 = st.columns(5)
    for col_widget, rtype, label in [
        (d1, "clusters", "Cluster Report"),
        (d2, "model_metrics", "Model Metrics"),
        (d3, "feature_importance", "Feature Importance"),
        (d4, "predictions", "Prediction History"),
        (d5, "churned", "Churned Sample"),
    ]:
        csv_text, fname = build_csv_report(rtype, registry, db)
        col_widget.download_button(
            label=f"⬇ {label}",
            data=csv_text,
            file_name=fname,
            mime="text/csv",
            use_container_width=True,
        )

    col_cm, col_roc = st.columns([1, 1.4])
    with col_cm:
        st.subheader("Confusion Matrix (Test Set)")
        cm = metrics_data["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Not Churned (0)", "Actual: Churned (1)"],
            columns=["Pred: Not Churned (0)", "Pred: Churned (1)"],
        )
        st.dataframe(cm_df, use_container_width=True)

    with col_roc:
        st.subheader(f"ROC Curve (AUC = {tm['roc_auc']:.4f})")
        roc_df = pd.DataFrame(
            {
                "False Positive Rate": metrics_data["roc_curve"]["fpr"],
                "True Positive Rate": metrics_data["roc_curve"]["tpr"],
            }
        )
        roc_chart = (
            alt.Chart(roc_df)
            .mark_area(line={"color": "#2563eb"}, color="rgba(37, 99, 235, 0.18)")
            .encode(x="False Positive Rate:Q", y="True Positive Rate:Q")
            .properties(height=280)
        )
        st.altair_chart(roc_chart, use_container_width=True)

    col_fi, col_age = st.columns(2)
    with col_fi:
        st.subheader("Top Feature Importances (Random Forest)")
        fi_df = pd.DataFrame(metrics_data["feature_importance"]["by_feature"][:12])
        fi_df["Importance (%)"] = (fi_df["importance"] * 100).round(2)
        fi_chart = (
            alt.Chart(fi_df)
            .mark_bar(color="#2563eb")
            .encode(
                x="Importance (%):Q",
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                tooltip=["feature", "Importance (%)"],
            )
            .properties(height=360)
        )
        st.altair_chart(fi_chart, use_container_width=True)

    with col_age:
        st.subheader("Customer Age Distribution")
        age_df = pd.DataFrame(
            {
                "Age Range": analytics_data["age_distribution"]["labels"],
                "Customers": analytics_data["age_distribution"]["counts"],
            }
        )
        age_chart = (
            alt.Chart(age_df)
            .mark_bar(color="#0ea5e9")
            .encode(x=alt.X("Age Range:N", sort=None), y="Customers:Q", tooltip=["Age Range", "Customers"])
            .properties(height=360)
        )
        st.altair_chart(age_chart, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 6: DATASET MANAGEMENT
# ---------------------------------------------------------------------------
elif page == "Dataset Management":
    st.title("Dataset Management & Schema Validation")
    st.caption("Upload a CSV dataset, validate schema, inspect missing values & duplicates, and refresh analytics")

    uploaded_file = st.file_uploader("Upload E-Commerce Customer CSV (25 expected columns)", type=["csv"])
    if uploaded_file is not None and st.button("Validate & Activate Dataset", type="primary"):
        try:
            os.makedirs(config.UPLOAD_DIR, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            saved_path = os.path.join(config.UPLOAD_DIR, f"{ts}_{uploaded_file.name}")
            with open(saved_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            up_df = pd.read_csv(saved_path)
            validation = validate_dataset(up_df)
            if not validation["is_valid"]:
                os.remove(saved_path)
                st.error("Validation failed: " + " | ".join(validation["errors"]))
            else:
                active_df = registry.set_active_dataset(saved_path)
                db.record_dataset_metadata(
                    filename=uploaded_file.name,
                    filepath=saved_path,
                    row_count=validation["row_count"],
                    col_count=validation["col_count"],
                    duplicate_count=validation["duplicate_count"],
                    missing_summary=validation["missing_summary"],
                )
                db.sync_customers_table(active_df)
                st.success(f"Activated `{uploaded_file.name}` ({len(active_df):,} rows).")
                st.rerun()
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    if st.button("Restore Default Dataset"):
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
        st.info("Default dataset restored.")
        st.rerun()

    active_rec = db.get_active_dataset_record()
    if active_rec:
        a1, a2, a3 = st.columns(3)
        a1.metric("Rows", f"{active_rec['row_count']:,}")
        a2.metric("Columns", str(active_rec["col_count"]))
        a3.metric("Duplicates", f"{active_rec['duplicate_count']:,}")

        st.subheader("Missing Value Summary")
        st.json(active_rec["missing_summary"])

    st.subheader("Dataset Preview (First 15 Rows)")
    st.dataframe(registry.get_dataset().head(15), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: ABOUT PROJECT
# ---------------------------------------------------------------------------
elif page == "About Project":
    st.title("About This B.Tech Capstone Project")
    st.markdown(
        """
        ### Project Objective
        Build an end-to-end AI/ML web application that analyzes e-commerce customer behaviour,
        predicts churn probability using supervised learning, segments customers into actionable
        cohorts using unsupervised clustering, and delivers interactive visual insights and retention guidance.

        ### Dataset & Machine Learning Pipeline
        - **Dataset:** `ecommerce_customer_churn_dataset.csv` (`50,000` records, `25` columns)
        - **Target:** `Churned` (`0` = Active / Not Churned, `1` = Churned)
        - **Feature Exclusion:** `Churned` and `Lifetime_Value` are excluded from both churn prediction and K-Means clustering inputs.
        - **Classification:** `RandomForestClassifier(n_estimators=100, random_state=42)` with training-set median/mode imputation, one-hot encoding, and `StandardScaler`.
        - **Segmentation:** `KMeans(n_clusters=3, random_state=42, n_init=10)` on scaled numeric features + `PCA(n_components=2)` for 2D visualization.
        """
    )
