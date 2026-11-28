# ChurnPulse AI — E-Commerce Customer Behaviour Analysis, Churn Prediction & Segmentation System

B.Tech Computer Science (AI & ML) Capstone Project.

## Features
- **Dashboard (`/`)**: Live KPIs (Total, Churned, Active Customers, Churn Rate), Churn Distribution, Customer Activity Comparison, Cart Abandonment Analysis, and Recent Activity.
- **Customer Behaviour (`/behaviour`)**: Searchable, sortable, paginated SQLite-backed explorer across all 50,000 customer records with Country, Gender, Churn, and Cluster filters.
- **Churn Prediction (`/prediction`)**: Real-time inference using the trained `RandomForestClassifier` (`88.74%` test accuracy, `0.9113` ROC-AUC), churn probability, risk level, K-Means cluster assignment, and tailored retention suggestions saved to SQLite.
- **Customer Segmentation (`/segmentation`)**: Unsupervised `KMeans(n_clusters=3)` profiles, churn rate per cluster, interactive 2D PCA scatter visualization, and live segment assignment (`/api/segment`).
- **Analytics & Reports (`/analytics`)**: Genuine train/test evaluation metrics, Confusion Matrix, ROC Curve, Random Forest Feature Importances, Age Distribution, and downloadable CSV reports.
- **Dataset Management (`/dataset`)**: CSV upload with strict 25-column schema validation, duplicate & missing-value audit, preview table, and live dashboard/database refresh.
- **About Project (`/about`)**: Project overview, methodology, tech stack, and editable team info.

## Setup & Running Locally

```bash
cd ecommerce-churn-system
pip install -r requirements.txt
python train_model.py   # Optional: models/ already contains trained .pkl artifacts
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.
