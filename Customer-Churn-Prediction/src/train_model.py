from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

def run_training(project_dir):
    project_dir = Path(project_dir)
    data_path = project_dir / "data" / "customer_churn.csv"
    output_dir = project_dir / "outputs"
    output_dir.mkdir(exist_ok=True)
    df = pd.read_csv(data_path)

    print("\n--- Data overview ---")
    print(df.head())
    print("\nMissing values before cleaning:\n", df.isnull().sum())
    print("\nStatistical summary:\n", df.describe(include="all"))

    df["monthly_charges"] = df["monthly_charges"].fillna(df["monthly_charges"].median())
    df["total_estimated_spend"] = df["tenure_months"] * df["monthly_charges"]
    df = df.drop_duplicates()

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="churn")
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.tight_layout()
    plt.savefig(output_dir / "churn_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="churn", y="tenure_months")
    plt.title("Tenure by Churn Status")
    plt.tight_layout()
    plt.savefig(output_dir / "tenure_by_churn.png", dpi=150)
    plt.close()

    db_path = output_dir / "churn_analysis.db"
    with sqlite3.connect(db_path) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
        sql_result = pd.read_sql_query(
            "SELECT contract_type, COUNT(*) AS customers, ROUND(AVG(churn), 3) AS churn_rate "
            "FROM customers GROUP BY contract_type ORDER BY churn_rate DESC", conn
        )
    sql_result.to_csv(output_dir / "sql_churn_by_contract.csv", index=False)
    print("\nSQL churn rate by contract:\n", sql_result)

    target = "churn"
    features = ["tenure_months", "monthly_charges", "support_calls",
                "contract_type", "internet_service", "payment_method",
                "total_estimated_spend"]
    X = df[features]
    y = df[target]
    numeric_features = ["tenure_months", "monthly_charges", "support_calls", "total_estimated_spend"]
    categorical_features = ["contract_type", "internet_service", "payment_method"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42)
    }
    results = []
    for name, estimator in models.items():
        model = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        scores = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0)
        }
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
        scores["cv_f1_mean"] = cv_scores.mean()
        results.append(scores)
        print(f"\n--- {name} ---")
        print(classification_report(y_test, predictions, zero_division=0))
        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(output_dir / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close()

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    results_df.to_csv(output_dir / "model_metrics.csv", index=False)
    print("\nModel comparison:\n", results_df.to_string(index=False))
    print(f"\nFinished. Outputs saved to: {output_dir}")

if __name__ == "__main__":
    run_training(Path(__file__).resolve().parents[1])

