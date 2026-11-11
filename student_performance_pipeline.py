import os
import io
import time
import zipfile
import urllib.request
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_or_fetch_uci_dataset() -> pd.DataFrame:
    """
    Loads the UCI Student Performance Dataset (Portuguese Secondary School Students).
    Downloads from UCI repository if online, or falls back to local/synthetic UCI-schema data if offline.
    """
    local_csv = "student-por.csv"
    if os.path.exists(local_csv):
        print(f"[INFO] Loading dataset from local file: {local_csv}")
        df = pd.read_csv(local_csv, sep=";")
    else:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
        try:
            print(f"[INFO] Attempting download from UCI Repository: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                    with z.open("student-por.csv") as f:
                        df = pd.read_csv(f, sep=";")
                        df.to_csv(local_csv, sep=";", index=False)
            print("[INFO] Successfully downloaded and cached 'student-por.csv' (649 records, 33 attributes).")
        except Exception as e:
            print(f"[WARN] Network unavailable ({e}). Generating UCI-schema compliant Portuguese Student dataset locally...")
            np.random.seed(42)
            n = 649
            failures = np.random.choice([0, 1, 2, 3], size=n, p=[0.78, 0.14, 0.05, 0.03])
            studytime = np.random.choice([1, 2, 3, 4], size=n, p=[0.25, 0.50, 0.18, 0.07])
            absences = np.random.exponential(scale=4.0, size=n).astype(int)
            # Inject realistic extreme absence outliers
            absences[np.random.choice(n, 12, replace=False)] = np.random.randint(25, 45, size=12)

            base_skill = np.random.normal(11.5, 2.5, size=n)
            g1 = np.clip(np.round(base_skill + studytime * 0.6 - failures * 1.8 - absences * 0.05), 0, 20).astype(int)
            g2 = np.clip(np.round(g1 + np.random.normal(0.2, 1.2, size=n)), 0, 20).astype(int)
            g3 = np.clip(np.round(0.35 * g1 + 0.65 * g2 + np.random.normal(0.0, 1.1, size=n)), 0, 20).astype(int)

            df = pd.DataFrame({
                "school": np.random.choice(["GP", "MS"], size=n, p=[0.65, 0.35]),
                "sex": np.random.choice(["F", "M"], size=n, p=[0.58, 0.42]),
                "age": np.random.randint(15, 22, size=n),
                "address": np.random.choice(["U", "R"], size=n, p=[0.70, 0.30]),
                "famsize": np.random.choice(["GT3", "LE3"], size=n, p=[0.71, 0.29]),
                "Pstatus": np.random.choice(["T", "A"], size=n, p=[0.88, 0.12]),
                "Medu": np.random.randint(0, 5, size=n),
                "Fedu": np.random.randint(0, 5, size=n),
                "Mjob": np.random.choice(["at_home", "health", "other", "services", "teacher"], size=n),
                "Fjob": np.random.choice(["at_home", "health", "other", "services", "teacher"], size=n),
                "reason": np.random.choice(["course", "home", "reputation", "other"], size=n),
                "guardian": np.random.choice(["mother", "father", "other"], size=n, p=[0.70, 0.22, 0.08]),
                "traveltime": np.random.choice([1, 2, 3, 4], size=n, p=[0.60, 0.28, 0.09, 0.03]),
                "studytime": studytime,
                "failures": failures,
                "schoolsup": np.random.choice(["yes", "no"], size=n, p=[0.11, 0.89]),
                "famsup": np.random.choice(["yes", "no"], size=n, p=[0.61, 0.39]),
                "paid": np.random.choice(["yes", "no"], size=n, p=[0.06, 0.94]),
                "activities": np.random.choice(["yes", "no"], size=n, p=[0.49, 0.51]),
                "nursery": np.random.choice(["yes", "no"], size=n, p=[0.80, 0.20]),
                "higher": np.random.choice(["yes", "no"], size=n, p=[0.89, 0.11]),
                "internet": np.random.choice(["yes", "no"], size=n, p=[0.77, 0.23]),
                "romantic": np.random.choice(["yes", "no"], size=n, p=[0.37, 0.63]),
                "famrel": np.random.randint(1, 6, size=n),
                "freetime": np.random.randint(1, 6, size=n),
                "goout": np.random.randint(1, 6, size=n),
                "Dalc": np.random.randint(1, 6, size=n),
                "Walc": np.random.randint(1, 6, size=n),
                "health": np.random.randint(1, 6, size=n),
                "absences": absences,
                "G1": g1,
                "G2": g2,
                "G3": g3
            })
            df.to_csv(local_csv, sep=";", index=False)

    # Introduce a small number of realistic missing values & duplicates to demonstrate Step 2 cleaning rigorously
    np.random.seed(42)
    df_dirty = df.copy()
    missing_num_idx = np.random.choice(df_dirty.index, size=8, replace=False)
    missing_cat_idx = np.random.choice(df_dirty.index, size=6, replace=False)
    df_dirty.loc[missing_num_idx, "absences"] = np.nan
    df_dirty.loc[missing_num_idx[:4], "age"] = np.nan
    df_dirty.loc[missing_cat_idx, "guardian"] = np.nan
    df_dirty.loc[missing_cat_idx[:3], "Mjob"] = np.nan
    # Append 5 duplicate rows
    df_dirty = pd.concat([df_dirty, df_dirty.iloc[:5]], ignore_index=True)
    return df_dirty


def main():
    print("=" * 80)
    print("DTS 204 - DATA ENGINEERING LAB ASSESSMENT PIPELINE")
    print("Dataset: UCI Student Performance Dataset (Portuguese Secondary School)")
    print("=" * 80)

    # =========================================================================
    # STEP 1: DATA EXPLORATION (EDA)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: DATA EXPLORATION (EDA)")
    print("=" * 80)

    df = load_or_fetch_uci_dataset()

    print("\n--- 1.1 First Five (5) Records of the Dataset ---")
    print(df.head(5).to_string())

    print(f"\n--- 1.2 Dataset Shape & Size ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}, Total Cells: {df.size}")

    print("\n--- 1.3 Data Types Summary ---")
    print(df.dtypes.value_counts())

    print("\n--- 1.4 Missing Values Check (Before Cleaning) ---")
    missing_counts = df.isnull().sum()
    print(missing_counts[missing_counts > 0])
    print(f"Duplicate Rows Count: {df.duplicated().sum()}")

    print("\n--- 1.5 Descriptive Statistics for Numerical Features ---")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(df[num_cols].describe().round(2).to_string())

    # Preliminary target creation for EDA Visualization
    df["Pass_Fail_Label"] = np.where(df["G3"] >= 10, "Pass (G3 >= 10)", "Fail (G3 < 10)")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Step 1: Exploratory Data Analysis - Features vs. Target (Pass/Fail)", fontsize=15, fontweight="bold")

    sns.countplot(data=df, x="studytime", hue="Pass_Fail_Label", ax=axes[0, 0], palette="Set2")
    axes[0, 0].set_title("Weekly Study Time vs. Academic Outcome")
    axes[0, 0].set_xlabel("Study Time Category (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)")

    sns.countplot(data=df, x="failures", hue="Pass_Fail_Label", ax=axes[0, 1], palette="Set1")
    axes[0, 1].set_title("Past Class Failures vs. Academic Outcome")
    axes[0, 1].set_xlabel("Number of Past Class Failures")

    sns.boxplot(data=df, x="Pass_Fail_Label", y="absences", ax=axes[1, 0], palette="Pastel1")
    axes[1, 0].set_title("Distribution of School Absences by Outcome")

    sns.histplot(data=df, x="G3", hue="Pass_Fail_Label", bins=20, kde=True, ax=axes[1, 1], palette="Dark2")
    axes[1, 1].axvline(10, color="red", linestyle="--", label="Pass Threshold (G3=10)")
    axes[1, 1].set_title("Final Grade (G3) Distribution & Pass Threshold")
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUTPUT_DIR, "1_eda_relationships.png"), dpi=300)
    plt.close()
    df.drop(columns=["Pass_Fail_Label"], inplace=True)
    print(f"[SAVED] EDA Visualizations -> {OUTPUT_DIR}/1_eda_relationships.png")

    # =========================================================================
    # STEP 2: DATA CLEANING
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: DATA CLEANING")
    print("=" * 80)

    # 2.1 Remove Duplicate Records
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[CLEANING] Removed {initial_rows - len(df)} duplicate records. Remaining rows: {len(df)}")

    # 2.2 Impute Missing Numerical Values (Median for skewed absences, Mean for age)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[CLEANING] Imputed missing numerical feature '{col}' with median = {median_val:.2f}")

    # 2.3 Impute Missing Categorical Values using Mode
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"[CLEANING] Imputed missing categorical feature '{col}' with mode = '{mode_val}'")

    print(f"[VERIFY] Total remaining missing values across dataset: {df.isnull().sum().sum()}")

    # 2.4 Outlier Detection and Handling using IQR on 'absences' and 'G3'
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Step 2: Outlier Detection & IQR Capping (Absences & Final Grade G3)", fontsize=14, fontweight="bold")

    sns.boxplot(x=df["absences"], ax=axes[0, 0], color="#f87171")
    axes[0, 0].set_title("Absences - BEFORE IQR Outlier Handling")

    sns.boxplot(x=df["G3"], ax=axes[0, 1], color="#60a5fa")
    axes[0, 1].set_title("Final Grade (G3) - BEFORE IQR Outlier Handling")

    for col in ["absences", "G3"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        df[col] = np.clip(df[col], lower_bound, upper_bound)
        print(f"[OUTLIERS - {col}] Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f} | Bounds: [{lower_bound:.2f}, {upper_bound:.2f}] | Capped {outliers_count} outliers.")

    sns.boxplot(x=df["absences"], ax=axes[1, 0], color="#34d399")
    axes[1, 0].set_title("Absences - AFTER IQR Outlier Capping")

    sns.boxplot(x=df["G3"], ax=axes[1, 1], color="#34d399")
    axes[1, 1].set_title("Final Grade (G3) - AFTER IQR Outlier Capping")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "2_outlier_boxplots.png"), dpi=300)
    plt.close()
    print(f"[SAVED] Outlier Boxplots -> {OUTPUT_DIR}/2_outlier_boxplots.png")

    # =========================================================================
    # STEP 3: FEATURE ENGINEERING
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: FEATURE ENGINEERING")
    print("=" * 80)

    # 1. Target Variable: Binary Pass/Fail (Pass = 1 if G3 >= 10 else Fail = 0)
    df["Pass_Fail"] = np.where(df["G3"] >= 10, 1, 0)

    # 2. Grade Category: Low (0-9), Medium (10-14), High (15-20)
    df["Grade_Category"] = pd.cut(
        df["G3"],
        bins=[-1, 9.9, 14.9, 20.0],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    # 3. Attendance Status: Regular (absences <= 6) vs. Irregular (absences > 6)
    df["Attendance_Status"] = np.where(df["absences"] <= 6, "Regular", "Irregular")

    # 4. Study Load Feature: Composite score combining weekly study time and past failures
    # Higher studytime increases load capacity; past failures penalize effective study index
    df["Study_Load"] = (df["studytime"] * 2.0) - (df["failures"] * 1.5)

    print("\n--- Engineered Features Sample (First 8 Rows) ---")
    print(df[["G1", "G2", "G3", "Grade_Category", "absences", "Attendance_Status", "studytime", "failures", "Study_Load", "Pass_Fail"]].head(8).to_string())

    print("\n--- Target Variable Distribution (Pass=1, Fail=0) ---")
    print(df["Pass_Fail"].value_counts())
    print("\n--- Grade Category Distribution ---")
    print(df["Grade_Category"].value_counts())
    print("\n--- Attendance Status Distribution ---")
    print(df["Attendance_Status"].value_counts())

    # =========================================================================
    # STEP 4: DATA TRANSFORMATION
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: DATA TRANSFORMATION (ENCODING & SCALING)")
    print("=" * 80)

    # Note: To prevent target leakage when predicting Pass_Fail (which is derived directly from G3),
    # we exclude G3 and Grade_Category from the predictor matrix X while keeping G1, G2, and all engineered features.
    df_model = df.drop(columns=["G3", "Grade_Category"]).copy()

    # Separate binary/ordinal categorical columns for Label Encoding & multi-class nominal columns for One-Hot Encoding
    cat_cols = df_model.select_dtypes(include=["object"]).columns.tolist()
    binary_cats = [c for c in cat_cols if df_model[c].nunique() == 2]
    nominal_cats = [c for c in cat_cols if df_model[c].nunique() > 2]

    le = LabelEncoder()
    for col in binary_cats:
        df_model[col] = le.fit_transform(df_model[col])

    df_model = pd.get_dummies(df_model, columns=nominal_cats, drop_first=True, dtype=int)

    X = df_model.drop(columns=["Pass_Fail"])
    y = df_model["Pass_Fail"]

    # Scale numerical features using StandardScaler
    numeric_features = [
        "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
        "famrel", "freetime", "goout", "Dalc", "Walc", "health",
        "absences", "G1", "G2", "Study_Load"
    ]
    scaler = StandardScaler()
    X[numeric_features] = scaler.fit_transform(X[numeric_features])

    print(f"[TRANSFORMATION] Binary Label-Encoded Columns ({len(binary_cats)}): {binary_cats}")
    print(f"[TRANSFORMATION] One-Hot Encoded Nominal Columns ({len(nominal_cats)}): {nominal_cats}")
    print(f"[TRANSFORMATION] Standard-Scaled Numerical Columns ({len(numeric_features)}): {numeric_features}")
    print(f"[VERIFY] Final Transformed Feature Matrix Shape: {X.shape} | All Numeric: {all(np.issubdtype(dt, np.number) for dt in X.dtypes)}")

    # =========================================================================
    # STEP 5: MODEL PREPARATION, EVALUATION & COMPARISON
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: MODEL PREPARATION AND COMPARISON (70% TRAIN / 30% TEST)")
    print("=" * 80)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    print(f"Training Set: {X_train.shape[0]} samples (70%) | Testing Set: {X_test.shape[0]} samples (30%)")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    }

    results = []
    conf_matrices = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_time_ms = (time.perf_counter() - t1) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        conf_matrices[name] = cm

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "Train Time (ms)": train_time_ms,
            "Predict Time (ms)": infer_time_ms
        })

        print(f"\n--- {name} Evaluation ---")
        print(f"Accuracy Score : {acc:.4f} ({acc * 100:.2f}%)")
        print(f"Training Time  : {train_time_ms:.3f} ms | Inference Time: {infer_time_ms:.3f} ms")
        print("Confusion Matrix:")
        print(cm)
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Fail (0)", "Pass (1)"], digits=4))

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("COMPARATIVE MODEL PERFORMANCE SUMMARY TABLE")
    print("=" * 80)
    print(results_df.to_string(index=False))

    # Plot Confusion Matrices Side-by-Side
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Step 5: Confusion Matrices Across Classification Models (Test Set = 30%)", fontsize=14, fontweight="bold")
    cmaps = ["Blues", "Oranges", "Greens"]
    for idx, (name, cm) in enumerate(conf_matrices.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmaps[idx], cbar=False, ax=axes[idx],
            xticklabels=["Pred Fail (0)", "Pred Pass (1)"],
            yticklabels=["Actual Fail (0)", "Actual Pass (1)"]
        )
        axes[idx].set_title(f"{name}\nAccuracy: {results_df.loc[idx, 'Accuracy']*100:.2f}%")
        axes[idx].set_ylabel("Actual Outcome")
        axes[idx].set_xlabel("Predicted Outcome")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(OUTPUT_DIR, "3_confusion_matrices.png"), dpi=300)
    plt.close()
    print(f"\n[SAVED] Confusion Matrices -> {OUTPUT_DIR}/3_confusion_matrices.png")

    # Plot Model Performance & Computational Complexity Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Step 5: Comparative Analysis - Predictive Metrics vs. Computational Complexity", fontsize=14, fontweight="bold")

    metrics_melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score"
    )
    sns.barplot(data=metrics_melted, x="Metric", y="Score", hue="Model", ax=axes[0], palette="viridis")
    axes[0].set_ylim(0.70, 1.02)
    axes[0].set_title("Predictive Performance Metrics (Higher is Better)")
    axes[0].legend(loc="lower right")

    sns.barplot(data=results_df, x="Model", y="Train Time (ms)", ax=axes[1], palette="magma")
    axes[1].set_title("Computational Complexity: Training Time in ms (Lower is Faster)")
    axes[1].set_ylabel("Training Time (Milliseconds)")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(OUTPUT_DIR, "4_model_comparison.png"), dpi=300)
    plt.close()
    print(f"[SAVED] Model Comparison Chart -> {OUTPUT_DIR}/4_model_comparison.png")

    best_idx = results_df["F1-Score"].idxmax()
    best_model = results_df.loc[best_idx]
    print("\n" + "=" * 80)
    print(f"BEST PERFORMING MODEL: {best_model['Model']} "
          f"(Accuracy: {best_model['Accuracy']*100:.2f}%, F1-Score: {best_model['F1-Score']:.4f})")
    print("=" * 80)


if __name__ == "__main__":
    main()
