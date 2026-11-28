"""SQLite database initialization and query helpers."""

import json
import os
import sqlite3
from datetime import datetime, timezone

import config


def get_connection():
    """Create a SQLite connection with Row factory enabled."""
    os.makedirs(config.DATABASE_DIR, exist_ok=True)
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize SQLite schema if tables do not exist."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                col_count INTEGER NOT NULL,
                duplicate_count INTEGER NOT NULL DEFAULT 0,
                missing_summary_json TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                Age REAL,
                Gender TEXT,
                Country TEXT,
                City TEXT,
                Membership_Years REAL,
                Login_Frequency REAL,
                Session_Duration_Avg REAL,
                Pages_Per_Session REAL,
                Cart_Abandonment_Rate REAL,
                Wishlist_Items REAL,
                Total_Purchases REAL,
                Average_Order_Value REAL,
                Days_Since_Last_Purchase REAL,
                Discount_Usage_Rate REAL,
                Returns_Rate REAL,
                Email_Open_Rate REAL,
                Customer_Service_Calls REAL,
                Product_Reviews_Written REAL,
                Social_Media_Engagement_Score REAL,
                Mobile_App_Usage REAL,
                Payment_Method_Diversity REAL,
                Lifetime_Value REAL,
                Credit_Balance REAL,
                Churned INTEGER,
                Signup_Quarter TEXT,
                Cluster INTEGER
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_customers_churned ON customers(Churned)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_customers_cluster ON customers(Cluster)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_customers_country ON customers(Country)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_inputs_json TEXT NOT NULL,
                predicted_churn INTEGER NOT NULL,
                churn_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                assigned_cluster INTEGER NOT NULL,
                retention_suggestions_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS model_info (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                roc_auc REAL NOT NULL,
                train_size INTEGER NOT NULL,
                test_size INTEGER NOT NULL,
                trained_at TEXT NOT NULL,
                metrics_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def sync_customers_table(df):
    """Replace active customer rows in SQLite with the active DataFrame."""
    cols = config.EXPECTED_DATASET_COLUMNS + ["Cluster"]
    insert_df = df[cols].copy()

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM customers")
        placeholders = ", ".join(["?"] * len(cols))
        col_list = ", ".join(cols)
        sql = f"INSERT INTO customers ({col_list}) VALUES ({placeholders})"
        records = [
            tuple(None if v != v else v for v in row)
            for row in insert_df.itertuples(index=False, name=None)
        ]
        cur.executemany(sql, records)
        conn.commit()
    finally:
        conn.close()


def record_dataset_metadata(
    filename, filepath, row_count, col_count, duplicate_count, missing_summary
):
    """Insert uploaded/default dataset metadata and mark it active."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE datasets SET is_active = 0")
        cur.execute(
            """
            INSERT INTO datasets (
                filename, filepath, row_count, col_count,
                duplicate_count, missing_summary_json, is_active, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                filename,
                filepath,
                int(row_count),
                int(col_count),
                int(duplicate_count),
                json.dumps(missing_summary),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_dataset_history(limit=10):
    """Return recent dataset records from SQLite."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM datasets ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["missing_summary"] = json.loads(item.pop("missing_summary_json"))
            result.append(item)
        return result
    finally:
        conn.close()


def get_active_dataset_record():
    """Return the currently active dataset record, if any."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM datasets WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["missing_summary"] = json.loads(item.pop("missing_summary_json"))
        return item
    finally:
        conn.close()


def sync_model_info(metrics):
    """Persist trained model evaluation metrics into SQLite."""
    conn = get_connection()
    try:
        test_m = metrics["test_metrics"]
        cur = conn.cursor()
        cur.execute("DELETE FROM model_info")
        cur.execute(
            """
            INSERT INTO model_info (
                model_name, algorithm, accuracy, precision_score,
                recall_score, f1_score, roc_auc, train_size,
                test_size, trained_at, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metrics["model_name"],
                metrics["algorithm"],
                test_m["accuracy"],
                test_m["precision"],
                test_m["recall"],
                test_m["f1_score"],
                test_m["roc_auc"],
                metrics["train_size"],
                metrics["test_size"],
                metrics["trained_at"],
                json.dumps(metrics),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def save_prediction(
    customer_inputs,
    predicted_churn,
    churn_probability,
    risk_level,
    assigned_cluster,
    retention_suggestions,
):
    """Store a prediction request and outcome in SQLite."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        created_at = datetime.now(timezone.utc).isoformat()
        cur.execute(
            """
            INSERT INTO predictions (
                customer_inputs_json, predicted_churn, churn_probability,
                risk_level, assigned_cluster, retention_suggestions_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                json.dumps(customer_inputs),
                int(predicted_churn),
                float(churn_probability),
                risk_level,
                int(assigned_cluster),
                json.dumps(retention_suggestions),
                created_at,
            ),
        )
        conn.commit()
        return cur.lastrowid, created_at
    finally:
        conn.close()


def get_recent_predictions(limit=20):
    """Fetch recent predictions stored in SQLite."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["customer_inputs"] = json.loads(item.pop("customer_inputs_json"))
            item["retention_suggestions"] = json.loads(
                item.pop("retention_suggestions_json")
            )
            results.append(item)
        return results
    finally:
        conn.close()


def query_customers(
    page=1,
    per_page=20,
    search="",
    country="",
    gender="",
    churned="",
    cluster="",
    signup_quarter="",
    sort_by="id",
    sort_dir="asc",
):
    """Query paginated and filtered customer records from SQLite."""
    allowed_sort = {
        "id",
        "Age",
        "Membership_Years",
        "Login_Frequency",
        "Session_Duration_Avg",
        "Pages_Per_Session",
        "Cart_Abandonment_Rate",
        "Total_Purchases",
        "Average_Order_Value",
        "Days_Since_Last_Purchase",
        "Returns_Rate",
        "Churned",
        "Cluster",
    }
    if sort_by not in allowed_sort:
        sort_by = "id"
    sort_order = "DESC" if str(sort_dir).lower() == "desc" else "ASC"

    conditions = []
    params = []

    if search:
        like_term = f"%{search}%"
        conditions.append(
            "(Country LIKE ? OR City LIKE ? OR Gender LIKE ? OR Signup_Quarter LIKE ? OR CAST(id AS TEXT) LIKE ?)"
        )
        params.extend([like_term, like_term, like_term, like_term, like_term])

    if country:
        conditions.append("Country = ?")
        params.append(country)

    if gender:
        conditions.append("Gender = ?")
        params.append(gender)

    if churned in ("0", "1", 0, 1):
        conditions.append("Churned = ?")
        params.append(int(churned))

    if cluster in ("0", "1", "2", 0, 1, 2):
        conditions.append("Cluster = ?")
        params.append(int(cluster))

    if signup_quarter:
        conditions.append("Signup_Quarter = ?")
        params.append(signup_quarter)

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    offset = (page - 1) * per_page

    conn = get_connection()
    try:
        total_filtered = conn.execute(
            f"SELECT COUNT(*) FROM customers {where_clause}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"""
            SELECT id, Age, Gender, Country, City, Membership_Years,
                   Login_Frequency, Session_Duration_Avg, Pages_Per_Session,
                   Cart_Abandonment_Rate, Total_Purchases, Average_Order_Value,
                   Days_Since_Last_Purchase, Discount_Usage_Rate, Returns_Rate,
                   Email_Open_Rate, Customer_Service_Calls, Churned,
                   Signup_Quarter, Cluster
            FROM customers
            {where_clause}
            ORDER BY {sort_by} {sort_order}
            LIMIT ? OFFSET ?
            """,
            params + [per_page, offset],
        ).fetchall()

        return {
            "items": [dict(r) for r in rows],
            "total": int(total_filtered),
            "page": page,
            "per_page": per_page,
            "total_pages": max(1, (int(total_filtered) + per_page - 1) // per_page),
        }
    finally:
        conn.close()
