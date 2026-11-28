"""Application configuration and schema constants for the E-Commerce Churn & Segmentation System."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATABASE_DIR = os.path.join(BASE_DIR, "database")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")

DEFAULT_DATASET_PATH = os.path.join(DATA_DIR, "ecommerce_customer_churn_dataset.csv")
DATABASE_PATH = os.path.join(DATABASE_DIR, "database.db")

CHURN_MODEL_PATH = os.path.join(MODELS_DIR, "churn_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
KMEANS_MODEL_PATH = os.path.join(MODELS_DIR, "kmeans_model.pkl")
CLUSTER_SCALER_PATH = os.path.join(MODELS_DIR, "cluster_scaler.pkl")
FEATURE_COLUMNS_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")
ARTIFACTS_PATH = os.path.join(MODELS_DIR, "preprocessing_artifacts.pkl")

TARGET_COLUMN = "Churned"
EXCLUDED_FEATURES = ["Churned", "Lifetime_Value"]

# Exact 25 columns in ecommerce_customer_churn_dataset.csv
EXPECTED_DATASET_COLUMNS = [
    "Age",
    "Gender",
    "Country",
    "City",
    "Membership_Years",
    "Login_Frequency",
    "Session_Duration_Avg",
    "Pages_Per_Session",
    "Cart_Abandonment_Rate",
    "Wishlist_Items",
    "Total_Purchases",
    "Average_Order_Value",
    "Days_Since_Last_Purchase",
    "Discount_Usage_Rate",
    "Returns_Rate",
    "Email_Open_Rate",
    "Customer_Service_Calls",
    "Product_Reviews_Written",
    "Social_Media_Engagement_Score",
    "Mobile_App_Usage",
    "Payment_Method_Diversity",
    "Lifetime_Value",
    "Credit_Balance",
    "Churned",
    "Signup_Quarter",
]

# Exact 23 input features used by the churn model (excluding Churned and Lifetime_Value)
MODEL_INPUT_COLUMNS = [
    col for col in EXPECTED_DATASET_COLUMNS if col not in EXCLUDED_FEATURES
]

CATEGORICAL_COLUMNS = ["Gender", "Country", "City", "Signup_Quarter"]

NUMERIC_INPUT_COLUMNS = [
    col for col in MODEL_INPUT_COLUMNS if col not in CATEGORICAL_COLUMNS
]

COUNTRY_CITIES = {
    "Australia": ["Adelaide", "Brisbane", "Melbourne", "Perth", "Sydney"],
    "Canada": ["Calgary", "Montreal", "Ottawa", "Toronto", "Vancouver"],
    "France": ["Lyon", "Marseille", "Nice", "Paris", "Toulouse"],
    "Germany": ["Berlin", "Cologne", "Frankfurt", "Hamburg", "Munich"],
    "India": ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Mumbai"],
    "Japan": ["Kyoto", "Nagoya", "Osaka", "Tokyo", "Yokohama"],
    "UK": ["Birmingham", "Glasgow", "Leeds", "London", "Manchester"],
    "USA": ["Chicago", "Houston", "Los Angeles", "New York", "Phoenix"],
}

GENDERS = ["Female", "Male", "Other"]
SIGNUP_QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB CSV upload limit
SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "capstone-ecommerce-churn-secret-key")
