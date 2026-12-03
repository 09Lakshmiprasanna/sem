# College Admission Prediction - works for BOTH datasets
#  Dataset 1: admission_data.csv                       -> Chance of Admit (number)  -> Regression
#  Dataset 2: genz_college_admission_prediction.csv    -> admission_status (category) -> Classification
# Keep this file and both CSV files in the SAME folder.

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # saves charts as images (no pop-up windows to close)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             accuracy_score, classification_report, confusion_matrix)

FOLDER = os.path.dirname(os.path.abspath(__file__))


def path(name):
    return os.path.join(FOLDER, name)


# ====================================================================
# PART 1 : DATASET 1  (Regression)
# ====================================================================
def run_dataset1():
    print("\n" + "=" * 60)
    print("DATASET 1 : admission_data.csv  (Regression)")
    print("=" * 60)

    df = pd.read_csv(path("admission_data.csv"))
    df.columns = df.columns.str.strip()
    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())

    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Dataset 1 - Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(path("d1_correlation_heatmap.png"))
    plt.close()

    X = df.drop("Chance of Admit", axis=1)
    y = df["Chance of Admit"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    rows, trained = [], {}
    for name, m in models.items():
        m.fit(X_train_s, y_train)
        p = m.predict(X_test_s)
        rows.append({"Model": name, "R2 Score": r2_score(y_test, p),
                     "MAE": mean_absolute_error(y_test, p),
                     "RMSE": np.sqrt(mean_squared_error(y_test, p))})
        trained[name] = m
    print("\nModel Comparison:\n", pd.DataFrame(rows).sort_values("R2 Score", ascending=False).to_string(index=False))

    best = trained["Linear Regression"]
    p = best.predict(X_test_s)
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, p, alpha=0.7)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
    plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title("Dataset 1 - Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(path("d1_actual_vs_predicted.png"))
    plt.close()

    imp = pd.Series(trained["Random Forest"].feature_importances_, index=X.columns).sort_values()
    imp.plot(kind="barh", figsize=(7, 5), title="Dataset 1 - Feature Importance")
    plt.tight_layout()
    plt.savefig(path("d1_feature_importance.png"))
    plt.close()

    new_student = pd.DataFrame([{"GRE Score": 320, "TOEFL Score": 110, "University Rating": 4,
                                 "SOP": 4.0, "LOR": 4.0, "CGPA": 9.0, "Research": 1}])
    chance = best.predict(scaler.transform(new_student))[0]
    print(f"\nPredicted chance of admission (sample student): {chance * 100:.2f}%")


# ====================================================================
# PART 2 : DATASET 2  (Classification)
# ====================================================================
def run_dataset2():
    print("\n" + "=" * 60)
    print("DATASET 2 : genz_college_admission_prediction.csv  (Classification)")
    print("=" * 60)

    df = pd.read_csv(path("genz_college_admission_prediction.csv"))
    df.columns = df.columns.str.strip()
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nTarget counts:\n", df["admission_status"].value_counts())

    # --- Cleaning ---
    df = df.drop(columns=["student_id"], errors="ignore")      # ID is not useful for prediction
    df = df.dropna(subset=["admission_status"])                 # need a target for every row

    # --- Target: text -> numbers ---
    target_names = sorted(df["admission_status"].astype(str).unique())
    df["admission_status"] = df["admission_status"].astype(str).map({n: i for i, n in enumerate(target_names)})
    print("\nTarget meaning:", {i: n for i, n in enumerate(target_names)})

    X = df.drop("admission_status", axis=1)
    y = df["admission_status"]

    # --- Fill missing values ---
    num_cols = X.select_dtypes(include="number").columns
    cat_cols = X.select_dtypes(exclude="number").columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    for c in cat_cols:
        X[c] = X[c].fillna(X[c].mode()[0])

    # --- Text columns (gender, state) -> numbers ---
    X = pd.get_dummies(X, columns=list(cat_cols), drop_first=True)

    # --- Correlation heatmap (numeric columns) ---
    plt.figure(figsize=(12, 9))
    sns.heatmap(X[num_cols].assign(admission_status=y).corr(), annot=True, fmt=".1f", cmap="coolwarm")
    plt.title("Dataset 2 - Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(path("d2_correlation_heatmap.png"))
    plt.close()

    # --- Split + scale ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    rows, trained = [], {}
    for name, m in models.items():
        m.fit(X_train_s, y_train)
        p = m.predict(X_test_s)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, p)})
        trained[name] = m
    res = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    print("\nModel Comparison:\n", res.to_string(index=False))

    best_name = res.iloc[0]["Model"]
    best = trained[best_name]
    p = best.predict(X_test_s)
    print(f"\nBest model: {best_name}")
    print("\nClassification Report:\n",
          classification_report(y_test, p, target_names=target_names, zero_division=0))

    # --- Confusion matrix ---
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, p), annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Dataset 2 - Confusion Matrix ({best_name})")
    plt.tight_layout()
    plt.savefig(path("d2_confusion_matrix.png"))
    plt.close()

    # --- Feature importance (Random Forest) ---
    imp = pd.Series(trained["Random Forest"].feature_importances_, index=X.columns).sort_values().tail(12)
    imp.plot(kind="barh", figsize=(8, 6), title="Dataset 2 - Top Features")
    plt.tight_layout()
    plt.savefig(path("d2_feature_importance.png"))
    plt.close()


if __name__ == "__main__":
    run_dataset1()
    run_dataset2()
    print("\nDone! Result images are saved in the same folder.")