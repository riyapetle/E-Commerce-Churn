"""Streamlit Cloud entrypoint — Premium SaaS-styled UI matching the Flask ChurnPulse AI dashboard."""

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

# ---------------------------------------------------------------------------
# GLOBAL PREMIUM CSS — matching Flask Bootstrap SaaS theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* ---- Page Background ---- */
    .stApp {
        background-color: #f4f7fc !important;
    }

    /* ---- Hide Streamlit chrome ---- */
    #MainMenu,
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    footer {
        display: none !important;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
        padding-top: 0 !important;
        min-width: 264px !important;
        max-width: 264px !important;
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: #475569 !important;
    }
    [data-testid="stSidebar"] .brand-bar {
        background: transparent !important;
        color: #0f172a !important;
        border-radius: 0 !important;
        border-bottom: 1px solid #e2e8f0;
        padding: 1.25rem 1rem !important;
        margin: 0 0 1rem !important;
    }
    [data-testid="stSidebar"] .brand-icon {
        width: 40px;
        height: 40px;
        display: grid;
        place-items: center;
        flex: 0 0 40px;
        border-radius: 12px;
        background: linear-gradient(135deg, #2563eb, #0ea5e9);
        font-size: 1.2rem !important;
    }
    [data-testid="stSidebar"] .brand-title {
        color: #0f172a !important;
        font-size: 0.98rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] .brand-sub {
        color: #64748b !important;
        font-size: 0.72rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
        gap: 0.25rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #475569 !important;
        padding: 0.62rem 0.85rem !important;
        margin: 0 !important;
        border-radius: 8px !important;
        display: block !important;
        transition: all 0.2s !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(37,99,235,0.22) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) [data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
        background: rgba(37,99,235,0.08) !important;
        color: #2563eb !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked):hover {
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: #ffffff !important;
    }

    /* ---- Match the Flask content canvas ---- */
    [data-testid="stAppViewContainer"] {
        background: #f4f7fc !important;
    }
    [data-testid="stMainBlockContainer"] {
        width: 100% !important;
        max-width: none !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding-top: 1.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-bottom: 2rem !important;
        box-sizing: border-box !important;
    }

    /* ---- KPI / Metric cards ---- */
    div[data-testid="stMetric"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        padding: 1.1rem 1.25rem !important;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06) !important;
        transition: box-shadow 0.2s !important;
    }
    div[data-testid="stMetric"]:hover {
        box-shadow: 0 8px 24px rgba(15,23,42,0.09) !important;
    }
    div[data-testid="stMetric"] label {
        font-size: 0.72rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        color: #64748b !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] p {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: normal !important;
        overflow-wrap: normal !important;
        hyphens: none !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {
        font-size: 1.25rem !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: keep-all !important;
    }
    .saas-card a {
        display: inline-block;
        white-space: nowrap;
    }
    [data-testid="stDownloadButton"] button {
        white-space: normal !important;
        word-break: normal !important;
        overflow-wrap: normal !important;
        hyphens: none !important;
    }

    @media (max-width: 1100px) {
        div[data-testid="stMetric"] {
            padding: 0.85rem 0.55rem !important;
        }
        [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {
            font-size: 1.1rem !important;
        }
        [data-testid="stDownloadButton"] button {
            font-size: 0.75rem !important;
            padding: 0.35rem 0.3rem !important;
        }
    }

    @media (max-width: 640px) {
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
            flex-wrap: wrap !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="column"] {
            flex: 1 1 calc(50% - 0.5rem) !important;
            min-width: calc(50% - 0.5rem) !important;
            max-width: calc(50% - 0.5rem) !important;
        }
    }

    /* ---- Section headings ---- */
    h1 { font-size: 1.55rem !important; font-weight: 800 !important; color: #0f172a !important; margin-bottom: 0.1rem !important; }
    h2 { font-size: 1.15rem !important; font-weight: 700 !important; color: #0f172a !important; }
    h3 { font-size: 1rem !important; font-weight: 700 !important; color: #0f172a !important; }
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] h5,
    [data-testid="stMain"] h6 {
        color: #0f172a !important;
    }
    [data-testid="stMain"] [data-testid="stWidgetLabel"],
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p {
        color: #475569 !important;
        font-weight: 600 !important;
    }

    /* ---- Saas Card wrapper ---- */
    .saas-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        color: #0f172a;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06);
        margin-bottom: 1rem;
    }
    .saas-card:hover {
        box-shadow: 0 8px 24px rgba(15,23,42,0.08);
    }

    /* ---- Status pills ---- */
    .pill {
        display: inline-flex; align-items: center; gap: 0.3rem;
        padding: 0.28rem 0.65rem; border-radius: 999px;
        font-size: 0.75rem; font-weight: 600;
    }
    .pill-success { background: rgba(16,185,129,0.12); color: #10b981; }
    .pill-danger  { background: rgba(239,68,68,0.12);  color: #ef4444; }
    .pill-warning { background: rgba(245,158,11,0.14); color: #f59e0b; }
    .pill-primary { background: rgba(37,99,235,0.1);   color: #2563eb; }

    /* ---- Dataframe ---- */
    [data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        overflow: hidden !important;
    }

    /* ---- Buttons ---- */
    .stButton button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 1.25rem !important;
        transition: all 0.2s !important;
    }
    .stButton button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        border: none !important;
        font-size: 1.25rem !important;
        white-space: nowrap !important;
    }
    .stButton button[kind="primary"]:hover {
        word-break: keep-all !important;
        box-shadow: 0 6px 20px rgba(37,99,235,0.45) !important;
        transform: translateY(-1px) !important;
    }

    /* ---- Download buttons ---- */
    .stDownloadButton button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }

    /* ---- Inputs / Selects ---- */
    .stSelectbox > div > div,
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        border-radius: 10px !important;
        border: 1px solid #e2e8f0 !important;
        background: #f8fafc !important;
        font-size: 0.88rem !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        background-color: #f8fafc !important;
        border-color: #e2e8f0 !important;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: #f8fafc !important;
        border-color: #e2e8f0 !important;
        border-radius: 10px !important;
    }
    [data-testid="stNumberInput"] button {
        color: #475569 !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [data-baseweb="popover"] [role="option"] {
        color: #0f172a !important;
        background-color: #ffffff !important;
    }

    /* ---- Alerts ---- */
    .stAlert {
        border-radius: 12px !important;
        font-size: 0.88rem !important;
    }

    /* ---- Divider ---- */
    hr { border-color: #e2e8f0 !important; }

    /* ---- Caption / small text ---- */
    .stCaption { color: #64748b !important; font-size: 0.8rem !important; }

    /* ---- Top brand bar ---- */
    .brand-bar {
        background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
        border-radius: 14px;
        padding: 1rem 1.25rem;
        color: #fff;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .brand-bar .brand-icon {
        font-size: 1.5rem;
    }
    .brand-bar .brand-title {
        font-size: 1rem; font-weight: 800; line-height: 1.1;
    }
    .brand-bar .brand-sub {
        font-size: 0.72rem; opacity: 0.85;
    }

    /* ---- Risk progress bar ---- */
    .risk-bar-wrap {
        background: #f1f5f9; border-radius: 999px;
        height: 10px; overflow: hidden; margin: 0.4rem 0;
        border: 1px solid #e2e8f0;
    }
    .risk-bar-fill {
        height: 100%; border-radius: 999px;
        transition: width 0.5s ease;
    }

    /* ---- Confusion matrix cells ---- */
    .cm-wrap { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
    .cm-cell {
        padding: 1rem; border-radius: 12px;
        text-align: center; border: 1px solid #e2e8f0;
    }
    .cm-tp, .cm-tn { background: rgba(16,185,129,0.1); border-color: rgba(16,185,129,0.3); }
    .cm-fp, .cm-fn { background: rgba(239,68,68,0.1);  border-color: rgba(239,68,68,0.3); }
    .cm-num { font-size: 1.6rem; font-weight: 800; }
    .cm-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; }
    .cm-desc  { font-size: 0.72rem; color: #94a3b8; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# BACKEND BOOTSTRAP
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="⚙️ Loading ML models and 50,000-row dataset...")
def init_backend():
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
analytics_data = compute_dashboard_and_analytics(registry)
metrics_data = registry.artifacts["evaluation_metrics"]


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-bar">
            <div class="brand-icon">📊</div>
            <div>
                <div class="brand-title">ChurnPulse AI</div>
                <div class="brand-sub">B.Tech AIML Capstone</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**OVERVIEW**")
    page = st.radio(
        "nav",
        [
            "🏠  Dashboard",
            "👥  Customer Behaviour",
            "⚡  Churn Prediction",
            "🔵  Customer Segmentation",
            "📈  Analytics & Reports",
            "🗄️  Dataset Management",
            "ℹ️  About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    health = registry.health_status()
    if health["models_loaded"]:
        st.markdown('<span class="pill pill-success">✓ ML Ready — RF + K-Means</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-danger">✗ Models Missing</span>', unsafe_allow_html=True)
    st.caption(f"Dataset: `{health['active_dataset_path']}`")

CLUSTER_COLORS = ["#2563eb", "#10b981", "#ef4444"]


def kpi_row(items):
    """Render a row of styled KPI metric cards."""
    cols = st.columns(len(items))
    for col, (label, value, delta, delta_color) in zip(cols, items):
        col.metric(label, value, delta=delta, delta_color=delta_color or "off")


def saas_card(content_fn, title=None):
    """Wrap content in a styled card div."""
    if title:
        st.markdown(f"<div class='saas-card'><h3>{title}</h3>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
    content_fn()
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
if page == "🏠  Dashboard":
    st.markdown("## 🏠 Executive Overview Dashboard")
    st.caption("Live KPIs, churn dynamics, and recent behaviour from your active dataset")
    st.divider()

    s = analytics_data["summary"]
    test_acc = round(metrics_data["test_metrics"]["accuracy"] * 100, 2)
    kpi_row([
        ("Total Customers", f"{s['total_customers']:,}", None, None),
        ("Churned Customers", f"{s['churned_customers']:,}", None, None),
        ("Active Customers", f"{s['active_customers']:,}", None, None),
        ("Overall Churn Rate", f"{s['churn_rate']}%", f"RF Accuracy: {test_acc}%", "off"),
    ])

    st.markdown(
        """
        <div class="saas-card" style="padding:0.85rem 1.25rem; margin-top:0.5rem;">
            <strong>⚡ Quick Actions</strong> &nbsp;
            <a href="?nav=prediction" style="
                background:#2563eb; color:#fff; padding:0.35rem 0.9rem;
                border-radius:8px; font-size:0.82rem; font-weight:600;
                text-decoration:none; margin-right:0.5rem;">
                Predict Customer Churn
            </a>
            <a href="?nav=segmentation" style="
                border:1px solid #2563eb; color:#2563eb; padding:0.35rem 0.9rem;
                border-radius:8px; font-size:0.82rem; font-weight:600;
                text-decoration:none; margin-right:0.5rem;">
                View K-Means Segments
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.markdown("### Churn Distribution")
        cd = analytics_data["churn_distribution"]
        donut_df = pd.DataFrame({"Status": cd["labels"], "Customers": cd["counts"]})
        donut = (
            alt.Chart(donut_df)
            .mark_arc(innerRadius=60, stroke="#ffffff", strokeWidth=2)
            .encode(
                theta="Customers:Q",
                color=alt.Color("Status:N", scale=alt.Scale(range=["#10b981", "#ef4444"])),
                tooltip=["Status", "Customers"],
            )
            .configure_view(strokeWidth=0)
            .properties(height=280)
        )
        st.altair_chart(donut, use_container_width=True)

    with col_right:
        st.markdown("### Customer Activity Comparison (Active vs Churned)")
        act = analytics_data["activity_comparison"]
        act_rows = (
            [{"Metric": m, "Group": "Active", "Average": v} for m, v in zip(act["labels"], act["active"])]
            + [{"Metric": m, "Group": "Churned", "Average": v} for m, v in zip(act["labels"], act["churned"])]
        )
        act_df = pd.DataFrame(act_rows)
        act_chart = (
            alt.Chart(act_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Metric:N", axis=alt.Axis(labelAngle=-20, labelFontSize=11)),
                y=alt.Y("Average:Q", axis=alt.Axis(labelFontSize=11)),
                color=alt.Color("Group:N", scale=alt.Scale(range=["#2563eb", "#ef4444"])),
                xOffset="Group:N",
                tooltip=["Metric", "Group", alt.Tooltip("Average:Q", format=".2f")],
            )
            .configure_view(strokeWidth=0)
            .properties(height=280)
        )
        st.altair_chart(act_chart, use_container_width=True)

    col_ab, col_rec = st.columns([1, 1.3])
    with col_ab:
        st.markdown("### Cart Abandonment Overview")
        ab = analytics_data["cart_abandonment_overview"]
        st.markdown(
            f'<span class="pill pill-warning">Avg: {ab["overall_avg"]}%</span> '
            f'<span class="pill pill-danger">Churned Avg: {ab["churned_avg"]}%</span> '
            f'<span class="pill pill-success">Active Avg: {ab["active_avg"]}%</span>',
            unsafe_allow_html=True,
        )
        ab_df = pd.DataFrame({"Band": ab["labels"], "Churn Rate (%)": ab["churn_rates"], "Customers": ab["counts"]})
        ab_chart = (
            alt.Chart(ab_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Band:N", sort=None, axis=alt.Axis(labelAngle=-15, labelFontSize=10)),
                y=alt.Y("Churn Rate (%):Q"),
                color=alt.Color("Churn Rate (%):Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Band", "Churn Rate (%)", "Customers"],
            )
            .configure_view(strokeWidth=0)
            .properties(height=260)
        )
        st.altair_chart(ab_chart, use_container_width=True)

    with col_rec:
        st.markdown("### Recent Customer Activity Snapshot")
        rec_df = pd.DataFrame(analytics_data["recent_customers"])
        st.dataframe(rec_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: CUSTOMER BEHAVIOUR
# ---------------------------------------------------------------------------
elif page == "👥  Customer Behaviour":
    st.markdown("## 👥 Customer Behaviour Explorer")
    st.caption("Search, filter, and inspect demographic and purchase metrics across all 50,000 records")
    st.divider()

    with st.container():
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1])
        search_term    = f1.text_input("🔍 Search (Country, City, ID)", "")
        country_val    = f2.selectbox("Country",  [""] + sorted(config.COUNTRY_CITIES.keys()))
        gender_val     = f3.selectbox("Gender",   [""] + config.GENDERS)
        churn_val      = f4.selectbox("Churn",    ["", "0", "1"], format_func=lambda x: {"": "All", "0": "Active", "1": "Churned"}[x])
        cluster_val    = f5.selectbox("Cluster",  ["", "0", "1", "2"], format_func=lambda x: "All" if x == "" else f"Cluster {x}")

        s1, s2, s3 = st.columns([2, 1, 1])
        sort_by  = s1.selectbox("Sort By", ["id", "Total_Purchases", "Average_Order_Value", "Cart_Abandonment_Rate", "Days_Since_Last_Purchase", "Login_Frequency", "Returns_Rate"])
        sort_dir = s2.selectbox("Order",   ["asc", "desc"])
        page_num = int(s3.number_input("Page", min_value=1, value=1, step=1))
        st.markdown("</div>", unsafe_allow_html=True)

    res = db.query_customers(
        page=page_num, per_page=20,
        search=search_term.strip(),
        country=country_val, gender=gender_val,
        churned=churn_val, cluster=cluster_val,
        sort_by=sort_by, sort_dir=sort_dir,
    )
    st.caption(f"**{res['total']:,}** matching customers — Page **{res['page']}** of **{res['total_pages']}**")
    df_display = pd.DataFrame(res["items"])
    st.dataframe(df_display, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3: CHURN PREDICTION
# ---------------------------------------------------------------------------
elif page == "⚡  Churn Prediction":
    st.markdown("## ⚡ AI Customer Churn Prediction")
    st.caption("Real-time inference using the trained Random Forest classifier (88.74% test accuracy, 0.9113 ROC-AUC)")
    st.divider()

    PRESETS = {
        "Loyal Customer Sample": {
            "Age": 35, "Gender": "Female", "Country": "India", "City": "Delhi",
            "Membership_Years": 4.5, "Login_Frequency": 26.0, "Session_Duration_Avg": 44.0,
            "Pages_Per_Session": 13.5, "Cart_Abandonment_Rate": 18.0, "Wishlist_Items": 8,
            "Total_Purchases": 28, "Average_Order_Value": 145.0, "Days_Since_Last_Purchase": 6,
            "Discount_Usage_Rate": 28.0, "Returns_Rate": 2.5, "Email_Open_Rate": 52.0,
            "Customer_Service_Calls": 1, "Product_Reviews_Written": 9,
            "Social_Media_Engagement_Score": 72.0, "Mobile_App_Usage": 48.0,
            "Payment_Method_Diversity": 4, "Credit_Balance": 4200.0, "Signup_Quarter": "Q1",
        },
        "At-Risk Customer Sample": {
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

    preset_choice = st.selectbox("Quick-fill preset profile", ["— Custom Input —"] + list(PRESETS.keys()))
    if preset_choice != "— Custom Input —":
        st.session_state.pred_defaults = dict(PRESETS[preset_choice])
        st.rerun()

    d = st.session_state.pred_defaults
    countries_list = sorted(config.COUNTRY_CITIES.keys())
    selected_country = st.selectbox("Country", countries_list,
        index=countries_list.index(d["Country"]) if d["Country"] in countries_list else 0)
    cities_list = config.COUNTRY_CITIES[selected_country]

    st.markdown("#### 👤 Demographics & Account")
    col_a, col_b, col_c = st.columns(3)
    age      = col_a.number_input("Age",              min_value=13, max_value=120, value=int(d["Age"]))
    gender   = col_b.selectbox("Gender",              config.GENDERS, index=config.GENDERS.index(d["Gender"]))
    city     = col_c.selectbox("City",                cities_list, index=cities_list.index(d["City"]) if d["City"] in cities_list else 0)
    col_d, col_e, col_f = st.columns(3)
    signup_q = col_d.selectbox("Signup Quarter",      config.SIGNUP_QUARTERS, index=config.SIGNUP_QUARTERS.index(d["Signup_Quarter"]))
    mem_yrs  = col_e.number_input("Membership Years", min_value=0.0, value=float(d["Membership_Years"]), step=0.1)
    login_fr = col_f.number_input("Login Frequency",  min_value=0.0, value=float(d["Login_Frequency"]), step=0.5)

    st.markdown("#### 📱 Platform Engagement")
    col_g, col_h, col_i = st.columns(3)
    sess_dur    = col_g.number_input("Session Duration Avg (min)",          min_value=0.0, value=float(d["Session_Duration_Avg"]), step=0.5)
    pages_sess  = col_h.number_input("Pages Per Session",                   min_value=0.0, value=float(d["Pages_Per_Session"]), step=0.1)
    mobile_use  = col_i.number_input("Mobile App Usage (0-100)",            min_value=0.0, max_value=100.0, value=float(d["Mobile_App_Usage"]), step=0.5)
    col_j, col_k, col_l = st.columns(3)
    social_sc   = col_j.number_input("Social Media Score (0-100)",          min_value=0.0, max_value=100.0, value=float(d["Social_Media_Engagement_Score"]), step=0.5)
    email_open  = col_k.number_input("Email Open Rate (%)",                 min_value=0.0, max_value=100.0, value=float(d["Email_Open_Rate"]), step=0.5)
    reviews     = col_l.number_input("Product Reviews Written",             min_value=0, value=int(d["Product_Reviews_Written"]))

    st.markdown("#### 🛒 Purchases, Cart & Service")
    col_m, col_n, col_o = st.columns(3)
    cart_ab     = col_m.number_input("Cart Abandonment Rate (%)",           min_value=0.0, max_value=100.0, value=float(d["Cart_Abandonment_Rate"]), step=0.5)
    wishlist    = col_n.number_input("Wishlist Items",                      min_value=0, value=int(d["Wishlist_Items"]))
    purchases   = col_o.number_input("Total Purchases",                    min_value=0, value=int(d["Total_Purchases"]))
    col_p, col_q, col_r = st.columns(3)
    aov         = col_p.number_input("Average Order Value ($)",             min_value=0.0, value=float(d["Average_Order_Value"]), step=1.0)
    days_last   = col_q.number_input("Days Since Last Purchase",            min_value=0, value=int(d["Days_Since_Last_Purchase"]))
    disc_rate   = col_r.number_input("Discount Usage Rate (%)",             min_value=0.0, max_value=100.0, value=float(d["Discount_Usage_Rate"]), step=0.5)
    col_s, col_t, col_u = st.columns(3)
    ret_rate    = col_s.number_input("Returns Rate (%)",                    min_value=0.0, max_value=100.0, value=float(d["Returns_Rate"]), step=0.5)
    svc_calls   = col_t.number_input("Customer Service Calls",              min_value=0, value=int(d["Customer_Service_Calls"]))
    pay_div     = col_u.number_input("Payment Method Diversity",            min_value=1, max_value=10, value=int(d["Payment_Method_Diversity"]))
    credit_bal  = st.number_input("Credit Balance ($)",                     min_value=0.0, value=float(d["Credit_Balance"]), step=10.0)

    predict_clicked = st.button("🔮  PREDICT CHURN", type="primary", use_container_width=True)

    if predict_clicked:
        payload = {
            "Age": age, "Gender": gender, "Country": selected_country, "City": city,
            "Membership_Years": mem_yrs, "Login_Frequency": login_fr,
            "Session_Duration_Avg": sess_dur, "Pages_Per_Session": pages_sess,
            "Cart_Abandonment_Rate": cart_ab, "Wishlist_Items": wishlist,
            "Total_Purchases": purchases, "Average_Order_Value": aov,
            "Days_Since_Last_Purchase": days_last, "Discount_Usage_Rate": disc_rate,
            "Returns_Rate": ret_rate, "Email_Open_Rate": email_open,
            "Customer_Service_Calls": svc_calls, "Product_Reviews_Written": reviews,
            "Social_Media_Engagement_Score": social_sc, "Mobile_App_Usage": mobile_use,
            "Payment_Method_Diversity": pay_div, "Credit_Balance": credit_bal,
            "Signup_Quarter": signup_q,
        }
        try:
            cleaned   = parse_and_validate_customer_input(payload)
            X_sc      = preprocess_for_prediction(cleaned, registry.artifacts, registry.scaler)
            pred_cls  = int(registry.churn_model.predict(X_sc)[0])
            proba     = float(registry.churn_model.predict_proba(X_sc)[0][1])
            cl_sc     = preprocess_for_clustering(cleaned, registry.artifacts, registry.cluster_scaler)
            cluster   = int(registry.kmeans_model.predict(cl_sc)[0])
            risk      = classify_risk(proba)
            sugg      = generate_retention_suggestions(cleaned, proba, cluster)
            pred_id, _= db.save_prediction(cleaned, pred_cls, proba, risk["level"], cluster, sugg)

            # Result Banner
            banner_color = "#ef4444" if pred_cls == 1 else "#10b981"
            banner_label = "⚠️ CHURN" if pred_cls == 1 else "✅ NOT CHURN"
            st.markdown(
                f"""
                <div class="saas-card" style="border-left: 5px solid {banner_color}; margin-top: 1rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
                        <div>
                            <div style="font-size:1.5rem; font-weight:800; color:{banner_color};">{banner_label}</div>
                            <div style="font-size:0.85rem; color:#64748b; margin-top:0.2rem;">{risk['description']}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#64748b;">Churn Probability</div>
                            <div style="font-size:1.6rem; font-weight:800; color:{banner_color};">{proba * 100:.2f}%</div>
                        </div>
                    </div>
                    <div class="risk-bar-wrap" style="margin-top:0.75rem;">
                        <div class="risk-bar-fill" style="width:{min(100, proba * 100):.1f}%; background:{banner_color};"></div>
                    </div>
                    <div style="display:flex; gap:1rem; margin-top:0.75rem; flex-wrap:wrap;">
                        <span class="pill pill-primary">Cluster {cluster}</span>
                        <span class="pill pill-{'danger' if risk['color']=='danger' else 'warning' if risk['color']=='warning' else 'success'}">{risk['level']}</span>
                        <span class="pill pill-primary">Prediction #{pred_id}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### 💡 Suggested Retention Actions")
            for item in sugg:
                priority_color = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}.get(item["priority"], "#2563eb")
                st.markdown(
                    f"""
                    <div class="saas-card" style="padding:0.75rem 1rem; margin-bottom:0.4rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="font-size:0.88rem;">{item['title']}</strong>
                            <span style="background:{priority_color}22; color:{priority_color}; padding:0.2rem 0.6rem;
                                border-radius:999px; font-size:0.72rem; font-weight:700;">{item['priority']}</span>
                        </div>
                        <div style="font-size:0.82rem; color:#475569; margin-top:0.3rem;">{item['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.markdown("#### 🕒 Recent Prediction History (SQLite)")
    history = db.get_recent_predictions(limit=10)
    if history:
        hist_df = pd.DataFrame([{
            "ID": h["id"],
            "Prediction": "Churn" if h["predicted_churn"] == 1 else "Not Churn",
            "Probability (%)": round(h["churn_probability"] * 100, 2),
            "Risk": h["risk_level"],
            "Cluster": f"Cluster {h['assigned_cluster']}",
            "Timestamp": h["created_at"][:19].replace("T", " "),
        } for h in history])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No predictions recorded yet — submit the form above to test.")


# ---------------------------------------------------------------------------
# PAGE 4: CUSTOMER SEGMENTATION
# ---------------------------------------------------------------------------
elif page == "🔵  Customer Segmentation":
    st.markdown("## 🔵 Intelligent Customer Segmentation (K-Means + PCA)")
    st.caption("Unsupervised clustering into 3 behavioural segments using StandardScaler and KMeans(n_clusters=3)")
    st.divider()

    cols = st.columns(3)
    for idx, cl in enumerate(analytics_data["clusters"]):
        with cols[idx]:
            badge_colors = {"danger": "#ef4444", "success": "#10b981", "primary": "#2563eb"}
            bc = badge_colors.get(cl["persona"]["badge"], "#2563eb")
            st.markdown(
                f"""
                <div class="saas-card" style="border-top: 4px solid {bc};">
                    <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase;
                        letter-spacing:0.06em; color:{bc}; margin-bottom:0.4rem;">Cluster {cl['cluster_id']}</div>
                    <div style="font-size:1.05rem; font-weight:800; color:#0f172a;">{cl['persona']['name']}</div>
                    <div style="font-size:0.8rem; color:#64748b; margin:0.4rem 0 0.75rem;">{cl['persona']['summary']}</div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.5rem;">
                        <div style="padding:0.5rem; border-radius:8px; border:1px solid #e2e8f0; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Customers</div>
                            <div style="font-weight:700; font-size:0.95rem;">{cl['customer_count']:,} ({cl['share_pct']}%)</div>
                        </div>
                        <div style="padding:0.5rem; border-radius:8px; border:1px solid #e2e8f0; text-align:center; background:rgba(239,68,68,0.06);">
                            <div style="font-size:0.68rem; color:#64748b;">Churn Rate</div>
                            <div style="font-weight:800; color:#ef4444; font-size:0.95rem;">{cl['churn_rate']}%</div>
                        </div>
                        <div style="padding:0.5rem; border-radius:8px; border:1px solid #e2e8f0; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Avg Purchases</div>
                            <div style="font-weight:700;">{cl['avg_total_purchases']}</div>
                        </div>
                        <div style="padding:0.5rem; border-radius:8px; border:1px solid #e2e8f0; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Avg Order Value</div>
                            <div style="font-weight:700;">${cl['avg_order_value']}</div>
                        </div>
                        <div style="padding:0.5rem; border-radius:8px; border:1px solid #e2e8f0; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Cart Abandonment</div>
                            <div style="font-weight:700;">{cl['avg_cart_abandonment']}%</div>
                        </div>
                        <div style="padding:0.5rem; border-radius:8px; border:1px solid #e2e8f0; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Login Freq</div>
                            <div style="font-weight:700;">{cl['avg_login_frequency']}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    ev = analytics_data["pca"]["explained_variance"]
    st.markdown(f"### 2D PCA Cluster Visualization")
    st.caption(f"Explained Variance: PC1 = {ev[0]}%  |  PC2 = {ev[1]}%  |  Total = {ev[0]+ev[1]:.2f}%")

    pca_rows = []
    for cid_str, pts in analytics_data["pca"]["points_by_cluster"].items():
        for p in pts:
            pca_rows.append({"PC1": p["x"], "PC2": p["y"], "Cluster": f"Cluster {cid_str}",
                             "Purchases": p["purchases"], "Abandonment (%)": p["abandonment"]})
    pca_df = pd.DataFrame(pca_rows)
    scatter = (
        alt.Chart(pca_df)
        .mark_circle(size=50, opacity=0.6)
        .encode(
            x=alt.X("PC1:Q", title="Principal Component 1"),
            y=alt.Y("PC2:Q", title="Principal Component 2"),
            color=alt.Color("Cluster:N", scale=alt.Scale(range=CLUSTER_COLORS)),
            tooltip=["Cluster", "PC1", "PC2", "Purchases", "Abandonment (%)"],
        )
        .configure_view(strokeWidth=0)
        .properties(height=420)
        .interactive()
    )
    st.altair_chart(scatter, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 5: ANALYTICS & REPORTS
# ---------------------------------------------------------------------------
elif page == "📈  Analytics & Reports":
    st.markdown("## 📈 Analytics & Genuine Model Evaluation")
    st.caption("Actual test-set classification metrics, ROC curve, confusion matrix, feature importances & CSV exports")
    st.divider()

    tm = metrics_data["test_metrics"]
    tr = metrics_data["train_metrics"]
    kpi_row([
        ("Test Accuracy",    f"{tm['accuracy']*100:.2f}%",  f"Train: {tr['accuracy']*100:.2f}%", "off"),
        ("Precision (Churn)", f"{tm['precision']*100:.2f}%", f"Weighted: {tm['precision_weighted']*100:.2f}%", "off"),
        ("Recall (Churn)",   f"{tm['recall']*100:.2f}%",    f"Weighted: {tm['recall_weighted']*100:.2f}%", "off"),
        ("F1-Score (Churn)", f"{tm['f1_score']*100:.2f}%",  f"Weighted: {tm['f1_weighted']*100:.2f}%", "off"),
        ("ROC-AUC",          f"{tm['roc_auc']:.4f}",        "Test Set", "off"),
    ])

    # CSV Downloads
    st.markdown("### 📥 Export CSV Reports")
    d1, d2, d3, d4, d5 = st.columns(5)
    for col_w, rtype, label in [
        (d1, "clusters",           "⬇ Cluster Report"),
        (d2, "model_metrics",      "⬇ Model Metrics"),
        (d3, "feature_importance", "⬇ Feature Importance"),
        (d4, "predictions",        "⬇ Prediction History"),
        (d5, "churned",            "⬇ Churned Sample"),
    ]:
        csv_text, fname = build_csv_report(rtype, registry, db)
        col_w.download_button(label=label, data=csv_text, file_name=fname, mime="text/csv", use_container_width=True)

    col_cm, col_roc = st.columns([1, 1.4])
    with col_cm:
        st.markdown("### Confusion Matrix (Test Set)")
        cm = metrics_data["confusion_matrix"]
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        st.markdown(
            f"""
            <div class="cm-wrap">
                <div class="cm-cell cm-tn">
                    <div class="cm-label">True Negative</div>
                    <div class="cm-num" style="color:#10b981;">{tn:,}</div>
                    <div class="cm-desc">Actual 0 · Pred 0</div>
                </div>
                <div class="cm-cell cm-fp">
                    <div class="cm-label">False Positive</div>
                    <div class="cm-num" style="color:#ef4444;">{fp:,}</div>
                    <div class="cm-desc">Actual 0 · Pred 1</div>
                </div>
                <div class="cm-cell cm-fn">
                    <div class="cm-label">False Negative</div>
                    <div class="cm-num" style="color:#ef4444;">{fn:,}</div>
                    <div class="cm-desc">Actual 1 · Pred 0</div>
                </div>
                <div class="cm-cell cm-tp">
                    <div class="cm-label">True Positive</div>
                    <div class="cm-num" style="color:#10b981;">{tp:,}</div>
                    <div class="cm-desc">Actual 1 · Pred 1</div>
                </div>
            </div>
            <div style="font-size:0.75rem; color:#94a3b8; margin-top:0.6rem;">
                Algorithm: {metrics_data['algorithm']} · {metrics_data['raw_feature_count']} raw features
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_roc:
        st.markdown(f"### ROC Curve &nbsp; <span class='pill pill-success'>AUC = {tm['roc_auc']:.4f}</span>", unsafe_allow_html=True)
        roc_df = pd.DataFrame({"FPR": metrics_data["roc_curve"]["fpr"], "TPR": metrics_data["roc_curve"]["tpr"]})
        roc_chart = (
            alt.Chart(roc_df)
            .mark_area(line={"color": "#2563eb", "strokeWidth": 2.5}, color="rgba(37,99,235,0.14)")
            .encode(x=alt.X("FPR:Q", title="False Positive Rate"), y=alt.Y("TPR:Q", title="True Positive Rate"))
            .configure_view(strokeWidth=0)
            .properties(height=280)
        )
        st.altair_chart(roc_chart, use_container_width=True)

    col_fi, col_age = st.columns(2)
    with col_fi:
        st.markdown("### Feature Importance (Random Forest)")
        fi_df = pd.DataFrame(metrics_data["feature_importance"]["by_feature"][:12])
        fi_df["Importance (%)"] = (fi_df["importance"] * 100).round(2)
        fi_chart = (
            alt.Chart(fi_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563eb")
            .encode(
                x=alt.X("Importance (%):Q"),
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                tooltip=["feature", "Importance (%)"],
            )
            .configure_view(strokeWidth=0)
            .properties(height=360)
        )
        st.altair_chart(fi_chart, use_container_width=True)

    with col_age:
        st.markdown("### Customer Age Distribution")
        age_df = pd.DataFrame({"Age Range": analytics_data["age_distribution"]["labels"],
                               "Customers": analytics_data["age_distribution"]["counts"]})
        age_chart = (
            alt.Chart(age_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#0ea5e9")
            .encode(x=alt.X("Age Range:N", sort=None, axis=alt.Axis(labelAngle=-30)),
                    y="Customers:Q", tooltip=["Age Range", "Customers"])
            .configure_view(strokeWidth=0)
            .properties(height=360)
        )
        st.altair_chart(age_chart, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 6: DATASET MANAGEMENT
# ---------------------------------------------------------------------------
elif page == "🗄️  Dataset Management":
    st.markdown("## 🗄️ Dataset Management & Schema Validation")
    st.caption("Upload a CSV dataset, validate schema, inspect missing values & duplicates, and refresh analytics")
    st.divider()

    col_up, col_info = st.columns(2)
    with col_up:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.markdown("**Upload E-Commerce Customer CSV**")
        st.caption("Validates all 25 required columns before updating SQLite and refreshing analytics.")
        uploaded_file = st.file_uploader("Choose CSV file (max 50 MB)", type=["csv"], label_visibility="collapsed")
        bu1, bu2 = st.columns(2)
        upload_clicked  = bu1.button("✅ Validate & Activate", type="primary", use_container_width=True, disabled=uploaded_file is None)
        restore_clicked = bu2.button("↩ Restore Default",     use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if upload_clicked and uploaded_file:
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
                    db.record_dataset_metadata(uploaded_file.name, saved_path,
                        validation["row_count"], validation["col_count"],
                        validation["duplicate_count"], validation["missing_summary"])
                    db.sync_customers_table(active_df)
                    st.success(f"Activated `{uploaded_file.name}` ({len(active_df):,} rows).")
                    st.rerun()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

        if restore_clicked:
            raw_df = pd.read_csv(config.DEFAULT_DATASET_PATH)
            validation = validate_dataset(raw_df)
            active_df = registry.set_active_dataset(config.DEFAULT_DATASET_PATH)
            db.record_dataset_metadata(os.path.basename(config.DEFAULT_DATASET_PATH), config.DEFAULT_DATASET_PATH,
                validation["row_count"], validation["col_count"],
                validation["duplicate_count"], validation["missing_summary"])
            db.sync_customers_table(active_df)
            st.info("Default dataset restored.")
            st.rerun()

    with col_info:
        active_rec = db.get_active_dataset_record()
        if active_rec:
            st.markdown(
                f"""
                <div class="saas-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
                        <strong>Active Dataset Summary</strong>
                        <span class="pill pill-success">{active_rec['filename']}</span>
                    </div>
                    <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:0.5rem; margin-bottom:0.75rem;">
                        <div style="border:1px solid #e2e8f0; border-radius:10px; padding:0.65rem; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Rows</div>
                            <div style="font-weight:800; font-size:1.1rem;">{active_rec['row_count']:,}</div>
                        </div>
                        <div style="border:1px solid #e2e8f0; border-radius:10px; padding:0.65rem; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Columns</div>
                            <div style="font-weight:800; font-size:1.1rem;">{active_rec['col_count']}</div>
                        </div>
                        <div style="border:1px solid #e2e8f0; border-radius:10px; padding:0.65rem; text-align:center;">
                            <div style="font-size:0.68rem; color:#64748b;">Duplicates</div>
                            <div style="font-weight:800; font-size:1.1rem;">{active_rec['duplicate_count']:,}</div>
                        </div>
                    </div>
                    <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#64748b; margin-bottom:0.4rem;">Missing Value Summary</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            missing = active_rec.get("missing_summary", {})
            if missing:
                pills_html = " ".join([
                    f'<span class="pill pill-warning">{col}: <strong>{cnt:,}</strong></span>'
                    for col, cnt in missing.items()
                ])
                st.markdown(pills_html, unsafe_allow_html=True)
            else:
                st.markdown('<span class="pill pill-success">0 missing values</span>', unsafe_allow_html=True)

    st.markdown("### Expected Model Schema (25 Columns)")
    excluded = {"Churned", "Lifetime_Value"}
    pills = " ".join([
        f'<span class="pill {'pill-warning' if c in excluded else 'pill-primary'}">{c}</span>'
        for c in config.EXPECTED_DATASET_COLUMNS
    ])
    st.markdown(f'<div style="display:flex; flex-wrap:wrap; gap:0.4rem;">{pills}</div>', unsafe_allow_html=True)
    st.caption("Churned = target variable · Lifetime_Value = excluded from ML prediction and clustering inputs.")

    st.markdown("### Dataset Preview (First 15 Rows)")
    st.dataframe(registry.get_dataset().head(15), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: ABOUT PROJECT
# ---------------------------------------------------------------------------
elif page == "ℹ️  About Project":
    st.markdown("## ℹ️ About This B.Tech Capstone Project")
    st.divider()

    col_obj, col_ds = st.columns(2)
    with col_obj:
        st.markdown(
            """
            <div class="saas-card">
                <h3>🎯 Project Objective</h3>
                <p style="color:#475569; font-size:0.88rem; line-height:1.7;">
                Build an end-to-end, production-style AI/ML web application that analyzes e-commerce
                customer behaviour, predicts customer churn probability using supervised learning,
                segments customers into actionable cohorts using unsupervised clustering, and delivers
                interactive visual insights and retention recommendations.
                </p>
                <h3 style="margin-top:1rem;">⚠️ Problem Statement</h3>
                <p style="color:#475569; font-size:0.88rem; line-height:1.7;">
                Acquiring new e-commerce customers is significantly more expensive than retaining existing ones.
                Online retailers struggle to identify subtle disengagement signals such as rising cart abandonment,
                declining login frequency, and high customer service call volume before customers churn.
                This system bridges raw behavioural data and retention decision-making through real-time ML inference.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_ds:
        tm = metrics_data["test_metrics"]
        st.markdown(
            f"""
            <div class="saas-card">
                <h3>📊 Dataset & ML Pipeline</h3>
                <ul style="color:#475569; font-size:0.86rem; line-height:1.9; padding-left:1rem;">
                    <li><strong>Dataset:</strong> ecommerce_customer_churn_dataset.csv (50,000 records, 25 columns)</li>
                    <li><strong>Target:</strong> <code>Churned</code> (0 = Active, 1 = Churned)</li>
                    <li><strong>Excluded from ML:</strong> <code>Churned</code> and <code>Lifetime_Value</code></li>
                    <li><strong>Classification:</strong> RandomForestClassifier(n_estimators=100, random_state=42)</li>
                    <li><strong>Test Accuracy:</strong> {tm['accuracy']*100:.2f}% &nbsp;|&nbsp; <strong>ROC-AUC:</strong> {tm['roc_auc']:.4f}</li>
                    <li><strong>Segmentation:</strong> KMeans(n_clusters=3, random_state=42, n_init=10)</li>
                    <li><strong>Visualization:</strong> PCA(n_components=2) for 2D cluster projection</li>
                    <li><strong>Preprocessing:</strong> Median/mode imputation + get_dummies + StandardScaler</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_tech, col_flow = st.columns([1, 1.2])
    with col_tech:
        st.markdown(
            """
            <div class="saas-card">
                <h3>🛠 Technology Stack</h3>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; font-size:0.82rem; color:#475569;">
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.5rem;"><strong>Frontend</strong><br>Streamlit, Altair, HTML/CSS</div>
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.5rem;"><strong>Backend</strong><br>Python, Flask (local), REST APIs</div>
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.5rem;"><strong>ML Stack</strong><br>Scikit-learn, Pandas, NumPy, Joblib</div>
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.5rem;"><strong>Database</strong><br>SQLite (database.db)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_flow:
        st.markdown(
            """
            <div class="saas-card">
                <h3>🔄 Project Workflow</h3>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; font-size:0.82rem; color:#475569; text-align:center;">
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.6rem;">
                        <div style="font-weight:700; color:#2563eb;">1. Data Ingestion</div>
                        <div>Schema check, dedup & missing value audit</div>
                    </div>
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.6rem;">
                        <div style="font-weight:700; color:#2563eb;">2. Preprocessing</div>
                        <div>Median/mode fill, dummies & StandardScaler</div>
                    </div>
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.6rem;">
                        <div style="font-weight:700; color:#2563eb;">3. ML Inference</div>
                        <div>Random Forest churn + K-Means cluster</div>
                    </div>
                    <div style="border:1px solid #e2e8f0; border-radius:8px; padding:0.6rem;">
                        <div style="font-weight:700; color:#2563eb;">4. Actionable UI</div>
                        <div>Risk alerts, PCA plot & CSV reports</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
