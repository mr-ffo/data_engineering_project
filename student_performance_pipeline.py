# =============================================================================
# IMPORTS: Loading the libraries (tools) our pipeline needs
# =============================================================================
# Built-in Python libraries (no pip install needed)
import os              # Lets Python check if files exist and create folders (like "outputs/")
import io              # Lets us treat downloaded raw bytes as a file in memory (no temp zip saved)
import time            # Used to measure how many milliseconds each ML model takes to train and predict
import zipfile         # Opens the .zip archive downloaded from the UCI website
import urllib.request  # Downloads files from a web URL
import warnings        # Controls warning messages printed in the terminal

# Data handling & math libraries
import numpy as np     # Fast math operations (arrays, random numbers, clipping outliers, np.where)
import pandas as pd    # Handles spreadsheet-like tables called DataFrames (rows and columns)

# Charting & visualization libraries
import matplotlib.pyplot as plt  # Core library for creating chart canvases and saving PNG images
import seaborn as sns            # Built on top of matplotlib; draws cleaner statistical charts easily

# Machine learning tools from scikit-learn (sklearn)
from sklearn.model_selection import train_test_split         # Splits data into 70% train / 30% test
from sklearn.preprocessing import LabelEncoder, StandardScaler # Turns text into numbers & scales numbers
from sklearn.linear_model import LogisticRegression          # Model 1: Linear classifier
from sklearn.tree import DecisionTreeClassifier              # Model 2: Single flowchart-style tree
from sklearn.ensemble import RandomForestClassifier          # Model 3: Group of 150 trees voting together
from sklearn.metrics import (                                # Tools to grade how accurate each model is
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# =============================================================================
# GLOBAL SETUP: Runs once as soon as the script starts
# =============================================================================
warnings.filterwarnings("ignore")                  # Hides harmless library warnings to keep output clean
sns.set_theme(style="whitegrid", palette="muted")  # Applies a clean grid background and soft colors to all charts
OUTPUT_DIR = "outputs"                             # Name of the folder where all 4 PNG charts will be saved
os.makedirs(OUTPUT_DIR, exist_ok=True)             # Creates "outputs/" if it doesn't exist; ignores if it does


# =============================================================================
# FUNCTION 1: load_or_fetch_uci_dataset()
# WHAT IT DOES: Gets the 33-column student dataset into Python as a DataFrame
#               and adds a few missing values + duplicates so Step 2 has real
#               errors to clean.
# HOW IT DOES IT:
#   1. Checks if "student-por.csv" is already saved on your laptop -> loads it.
#   2. If not found, tries to download student.zip from the UCI website.
#   3. If there is no internet, generates a matching 649-row dataset offline
#      and saves it as "student-por.csv" for future runs.
#   4. Intentionally adds blank (NaN) cells and 5 duplicate rows at the end.
# =============================================================================
def load_or_fetch_uci_dataset() -> pd.DataFrame:
    local_csv = "student-por.csv"

    # CASE 1: The CSV file is already in our project folder (this is what runs now!)
    if os.path.exists(local_csv):
        print(f"[INFO] Loading dataset from local file: {local_csv}")
        df = pd.read_csv(local_csv, sep=";")  # UCI files use semicolons (;) instead of commas to separate columns

    else:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"

        # CASE 2: File not found locally -> try downloading it from the UCI website
        try:
            print(f"[INFO] Attempting download from UCI Repository: {url}")
            # Add a browser User-Agent header so the server doesn't block our script
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                # Read the zip directly from memory without saving student.zip to disk
                with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
                    with z.open("student-por.csv") as f:
                        df = pd.read_csv(f, sep=";")
                        df.to_csv(local_csv, sep=";", index=False)  # Save locally so we don't have to download again
            print("[INFO] Successfully downloaded and cached 'student-por.csv' (649 records, 33 attributes).")

        # CASE 3: Download failed (no internet) -> generate a realistic offline backup matching UCI's 33 columns
        except Exception as e:
            print(f"[WARN] Network unavailable ({e}). Generating UCI-schema compliant Portuguese Student dataset locally...")
            np.random.seed(42)  # Fixes randomness so the exact same 649 students are generated every time
            n = 649             # Same number of rows as the official UCI Portuguese dataset

            # Generate key academic habits with realistic probabilities (p=...)
            failures = np.random.choice([0, 1, 2, 3], size=n, p=[0.78, 0.14, 0.05, 0.03])
            studytime = np.random.choice([1, 2, 3, 4], size=n, p=[0.25, 0.50, 0.18, 0.07])
            absences = np.random.exponential(scale=4.0, size=n).astype(int)
            # Pick 12 random students and give them extreme absences (25–44) so we have outliers to clean
            absences[np.random.choice(n, 12, replace=False)] = np.random.randint(25, 45, size=12)

            # Generate correlated term grades (G1 -> G2 -> G3), capped strictly between 0 and 20
            base_skill = np.random.normal(11.5, 2.5, size=n)
            g1 = np.clip(np.round(base_skill + studytime * 0.6 - failures * 1.8 - absences * 0.05), 0, 20).astype(int)
            g2 = np.clip(np.round(g1 + np.random.normal(0.2, 1.2, size=n)), 0, 20).astype(int)
            g3 = np.clip(np.round(0.35 * g1 + 0.65 * g2 + np.random.normal(0.0, 1.1, size=n)), 0, 20).astype(int)

            # Combine all 33 columns into a Pandas DataFrame table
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
            df.to_csv(local_csv, sep=";", index=False)  # Save the generated table as student-por.csv

    # Inject a few realistic missing values (NaN) and duplicates so we can prove our Step 2 cleaning works
    np.random.seed(42)  # Same seed ensures the exact same rows are turned blank every run
    df_dirty = df.copy()
    missing_num_idx = np.random.choice(df_dirty.index, size=8, replace=False)  # 8 random row positions for numbers
    missing_cat_idx = np.random.choice(df_dirty.index, size=6, replace=False)  # 6 random row positions for text

    df_dirty.loc[missing_num_idx, "absences"] = np.nan     # Make 8 absences blank
    df_dirty.loc[missing_num_idx[:4], "age"] = np.nan      # Make 4 ages blank
    df_dirty.loc[missing_cat_idx, "guardian"] = np.nan     # Make 6 guardians blank
    df_dirty.loc[missing_cat_idx[:3], "Mjob"] = np.nan     # Make 3 mother's jobs blank

    # Copy the first 5 rows and paste them at the bottom to create 5 duplicate students (649 -> 654 rows)
    df_dirty = pd.concat([df_dirty, df_dirty.iloc[:5]], ignore_index=True)
    return df_dirty


# =============================================================================
# FUNCTION 2: main()
# WHAT IT DOES: Runs the entire 5-stage Data Engineering & ML pipeline in order:
#   Step 1: Explore Data (inspect table + save EDA charts)
#   Step 2: Clean Data (remove duplicates, fill blanks, cap outliers)
#   Step 3: Feature Engineering (create 4 new required columns)
#   Step 4: Data Transformation (encode text to numbers + scale numbers)
#   Step 5: Model Training & Comparison (train 3 models + evaluate + save charts)
# =============================================================================
def main():
    print("=" * 80)
    print("DTS 204 - DATA ENGINEERING LAB ASSESSMENT PIPELINE")
    print("Dataset: UCI Student Performance Dataset (Portuguese Secondary School)")
    print("=" * 80)

    # =========================================================================
    # STEP 1: DATA EXPLORATION (EDA)
    # WHAT: Inspect the raw dataset before making any changes.
    # HOW:  Print sample rows, size, data types, blanks, duplicates, and stats,
    #       then draw 4 charts comparing features against Pass/Fail.
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: DATA EXPLORATION (EDA)")
    print("=" * 80)

    df = load_or_fetch_uci_dataset()  # Call Function 1 above to get the 654-row raw table

    print("\n--- 1.1 First Five (5) Records of the Dataset ---")
    print(df.head(5).to_string())     # .head(5) grabs the top 5 rows; .to_string() prints all columns without hiding

    print(f"\n--- 1.2 Dataset Shape & Size ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}, Total Cells: {df.size}")

    print("\n--- 1.3 Data Types Summary ---")
    print(df.dtypes.value_counts())   # Counts how many columns are text (object), whole numbers (int64), or decimals (float64)

    print("\n--- 1.4 Missing Values Check (Before Cleaning) ---")
    missing_counts = df.isnull().sum()               # Counts blank (NaN) cells inside every column
    print(missing_counts[missing_counts > 0])        # Prints only columns that actually have at least 1 blank
    print(f"Duplicate Rows Count: {df.duplicated().sum()}")  # Counts exact repeated rows

    print("\n--- 1.5 Descriptive Statistics for Numerical Features ---")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()  # Gets names of all numeric columns
    print(df[num_cols].describe().round(2).to_string())                # Prints count, mean, std, min, 25%, 50%, 75%, max

    # Create a temporary readable label ("Pass" vs "Fail") just to color-code our Step 1 charts
    df["Pass_Fail_Label"] = np.where(df["G3"] >= 10, "Pass (G3 >= 10)", "Fail (G3 < 10)")

    # Create a blank 2x2 grid canvas to hold 4 charts side by side
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Step 1: Exploratory Data Analysis - Features vs. Target (Pass/Fail)", fontsize=15, fontweight="bold")

    # Top-left chart: Bar count of weekly study time split by Pass/Fail
    sns.countplot(data=df, x="studytime", hue="Pass_Fail_Label", ax=axes[0, 0], palette="Set2")
    axes[0, 0].set_title("Weekly Study Time vs. Academic Outcome")
    axes[0, 0].set_xlabel("Study Time Category (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)")

    # Top-right chart: Bar count of past class failures split by Pass/Fail
    sns.countplot(data=df, x="failures", hue="Pass_Fail_Label", ax=axes[0, 1], palette="Set1")
    axes[0, 1].set_title("Past Class Failures vs. Academic Outcome")
    axes[0, 1].set_xlabel("Number of Past Class Failures")

    # Bottom-left chart: Boxplot showing spread & extreme dots (outliers) of absences
    sns.boxplot(data=df, x="Pass_Fail_Label", y="absences", ax=axes[1, 0], palette="Pastel1")
    axes[1, 0].set_title("Distribution of School Absences by Outcome")

    # Bottom-right chart: Histogram of final grade G3 with a red dashed line at the pass mark (10)
    sns.histplot(data=df, x="G3", hue="Pass_Fail_Label", bins=20, kde=True, ax=axes[1, 1], palette="Dark2")
    axes[1, 1].axvline(10, color="red", linestyle="--", label="Pass Threshold (G3=10)")
    axes[1, 1].set_title("Final Grade (G3) Distribution & Pass Threshold")
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])                                  # Prevents titles/labels from overlapping
    plt.savefig(os.path.join(OUTPUT_DIR, "1_eda_relationships.png"), dpi=300)  # Saves high-res PNG to outputs/
    plt.close()                                                             # Frees chart memory
    df.drop(columns=["Pass_Fail_Label"], inplace=True)                      # Deletes the temporary chart label
    print(f"[SAVED] EDA Visualizations -> {OUTPUT_DIR}/1_eda_relationships.png")

    # =========================================================================
    # STEP 2: DATA CLEANING
    # WHAT: Fix bad data so ML models don't crash on blanks or get skewed by outliers.
    # HOW:  Drop duplicates, fill blank numbers with median, fill blank text with
    #       mode (most frequent), and cap extreme values using the IQR rule.
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: DATA CLEANING")
    print("=" * 80)

    # 2.1 Remove Duplicate Records
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)            # Deletes exact duplicate rows (654 -> 649)
    df.reset_index(drop=True, inplace=True)     # Re-numbers row IDs cleanly from 0 to 648
    print(f"[CLEANING] Removed {initial_rows - len(df)} duplicate records. Remaining rows: {len(df)}")

    # 2.2 Impute Missing Numerical Values using the Median (middle value — not skewed by extreme numbers)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[CLEANING] Imputed missing numerical feature '{col}' with median = {median_val:.2f}")

    # 2.3 Impute Missing Categorical (Text) Values using the Mode (most common word in that column)
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]        # .mode() returns a list of top values; [0] picks the first one
            df[col].fillna(mode_val, inplace=True)
            print(f"[CLEANING] Imputed missing categorical feature '{col}' with mode = '{mode_val}'")

    print(f"[VERIFY] Total remaining missing values across dataset: {df.isnull().sum().sum()}")

    # 2.4 Outlier Detection and Handling using the IQR (Interquartile Range) method
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Step 2: Outlier Detection & IQR Capping (Absences & Final Grade G3)", fontsize=14, fontweight="bold")

    # Draw TOP row boxplots BEFORE capping outliers
    sns.boxplot(x=df["absences"], ax=axes[0, 0], color="#f87171")
    axes[0, 0].set_title("Absences - BEFORE IQR Outlier Handling")
    sns.boxplot(x=df["G3"], ax=axes[0, 1], color="#60a5fa")
    axes[0, 1].set_title("Final Grade (G3) - BEFORE IQR Outlier Handling")

    # For both 'absences' and 'G3', pull extreme values down/up to the allowed fence (Winsorization/capping)
    for col in ["absences", "G3"]:
        Q1 = df[col].quantile(0.25)       # 25th percentile (bottom quarter)
        Q3 = df[col].quantile(0.75)       # 75th percentile (top quarter)
        IQR = Q3 - Q1                     # Spread of the middle 50% of students
        lower_bound = Q1 - 1.5 * IQR      # Minimum allowed normal value
        upper_bound = Q3 + 1.5 * IQR      # Maximum allowed normal value
        outliers_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        df[col] = np.clip(df[col], lower_bound, upper_bound)  # Clamps values outside [lower_bound, upper_bound]
        print(f"[OUTLIERS - {col}] Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f} | Bounds: [{lower_bound:.2f}, {upper_bound:.2f}] | Capped {outliers_count} outliers.")

    # Draw BOTTOM row boxplots AFTER capping outliers (no extreme dots left)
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
    # WHAT: Create 4 brand-new columns required by the lab instructions.
    # HOW:  Derive Pass/Fail, Grade_Category, Attendance_Status, and Study_Load
    #       from existing grade, absence, studytime, and failure columns.
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: FEATURE ENGINEERING")
    print("=" * 80)

    # 1. Target Variable: 1 = Pass (if final grade G3 >= 10), 0 = Fail (if G3 < 10)
    df["Pass_Fail"] = np.where(df["G3"] >= 10, 1, 0)

    # 2. Grade Category: pd.cut() slices numeric G3 scores into 3 labeled buckets
    df["Grade_Category"] = pd.cut(
        df["G3"],
        bins=[-1, 9.9, 14.9, 20.0],       # Ranges: 0–9 -> Low, 10–14 -> Medium, 15–20 -> High
        labels=["Low", "Medium", "High"]
    ).astype(str)

    # 3. Attendance Status: Regular (6 or fewer missed classes) vs Irregular (more than 6)
    df["Attendance_Status"] = np.where(df["absences"] <= 6, "Regular", "Irregular")

    # 4. Study Load Feature: Composite formula that rewards study time and penalizes past failures
    df["Study_Load"] = (df["studytime"] * 2.0) - (df["failures"] * 1.5)

    print("\n--- Engineered Features Sample (First 8 Rows) ---")
    print(df[["G1", "G2", "G3", "Grade_Category", "absences", "Attendance_Status", "studytime", "failures", "Study_Load", "Pass_Fail"]].head(8).to_string())

    # Show counts for each of the new categorical/binary columns
    print("\n--- Target Variable Distribution (Pass=1, Fail=0) ---")
    print(df["Pass_Fail"].value_counts())
    print("\n--- Grade Category Distribution ---")
    print(df["Grade_Category"].value_counts())
    print("\n--- Attendance Status Distribution ---")
    print(df["Attendance_Status"].value_counts())

    # =========================================================================
    # STEP 4: DATA TRANSFORMATION (ENCODING & SCALING)
    # WHAT: Convert the table into 100% scaled numbers so ML math works properly.
    # HOW:  Drop leaky grade columns, Label-Encode 2-option text, One-Hot-Encode
    #       multi-option text, and normalize numeric ranges with StandardScaler.
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: DATA TRANSFORMATION (ENCODING & SCALING)")
    print("=" * 80)

    # Drop G3 and Grade_Category to prevent DATA LEAKAGE (since Pass_Fail comes directly from G3,
    # keeping them would be like giving the models the exam answer key during training).
    df_model = df.drop(columns=["G3", "Grade_Category"]).copy()

    # Separate text columns into 2-choice (e.g., yes/no, M/F) vs multi-choice (e.g., job types)
    cat_cols = df_model.select_dtypes(include=["object"]).columns.tolist()
    binary_cats = [c for c in cat_cols if df_model[c].nunique() == 2]
    nominal_cats = [c for c in cat_cols if df_model[c].nunique() > 2]

    # Label Encoding: flips 2-choice text columns into 0 and 1
    le = LabelEncoder()
    for col in binary_cats:
        df_model[col] = le.fit_transform(df_model[col])

    # One-Hot Encoding: creates separate 0/1 columns for multi-choice categories
    # drop_first=True avoids redundant duplicate columns (the dummy variable trap)
    df_model = pd.get_dummies(df_model, columns=nominal_cats, drop_first=True, dtype=int)

    # Split table into X (input clues = 43 columns) and y (target answer = Pass_Fail)
    X = df_model.drop(columns=["Pass_Fail"])
    y = df_model["Pass_Fail"]

    # StandardScaler shifts every number column to mean = 0 and std = 1 so large ranges (like age 15–21)
    # don't unfairly overpower small ranges (like studytime 1–4) in Logistic Regression.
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
    # WHAT: Train and compare 3 classifiers on unseen test students.
    # HOW:  Split 70% train / 30% test, time each model's fit() & predict(),
    #       calculate accuracy/precision/recall/F1, and save comparison charts.
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: MODEL PREPARATION AND COMPARISON (70% TRAIN / 30% TEST)")
    print("=" * 80)

    # stratify=y keeps the exact same Pass/Fail percentage in both the training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    print(f"Training Set: {X_train.shape[0]} samples (70%) | Testing Set: {X_test.shape[0]} samples (30%)")

    # Dictionary holding the 3 classifiers we want to benchmark
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),          # Limited depth to curb overfitting
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)  # 150 trees voting together
    }

    results = []        # Will store one summary dict per model for our comparison table
    conf_matrices = {}  # Will store each model's 2x2 confusion matrix for plotting

    # Loop through all 3 models, train each one, test it, and record its scores
    for name, model in models.items():
        # Measure training time in milliseconds
        t0 = time.perf_counter()
        model.fit(X_train, y_train)                   # Model learns patterns from the 454 training students
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        # Measure prediction (inference) time in milliseconds
        t1 = time.perf_counter()
        y_pred = model.predict(X_test)                # Model guesses Pass/Fail for the 195 unseen test students
        infer_time_ms = (time.perf_counter() - t1) * 1000.0

        # Compare predicted answers (y_pred) against actual answers (y_test)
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

    # Convert our list of result dicts into a neat side-by-side table
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("COMPARATIVE MODEL PERFORMANCE SUMMARY TABLE")
    print("=" * 80)
    print(results_df.to_string(index=False))

    # Chart 3: Plot all 3 Confusion Matrices side by side as color-coded heatmaps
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

    # Chart 4: Left = Accuracy/Precision/Recall/F1 bars | Right = Training Time bars
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Step 5: Comparative Analysis - Predictive Metrics vs. Computational Complexity", fontsize=14, fontweight="bold")

    # .melt() reshapes the wide summary table into a tall format that Seaborn needs for grouped bars
    metrics_melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score"
    )
    sns.barplot(data=metrics_melted, x="Metric", y="Score", hue="Model", ax=axes[0], palette="viridis")
    axes[0].set_ylim(0.70, 1.02)  # Zooms y-axis in on 0.70–1.02 so the differences between models are easy to see
    axes[0].set_title("Predictive Performance Metrics (Higher is Better)")
    axes[0].legend(loc="lower right")

    sns.barplot(data=results_df, x="Model", y="Train Time (ms)", ax=axes[1], palette="magma")
    axes[1].set_title("Computational Complexity: Training Time in ms (Lower is Faster)")
    axes[1].set_ylabel("Training Time (Milliseconds)")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(OUTPUT_DIR, "4_model_comparison.png"), dpi=300)
    plt.close()
    print(f"[SAVED] Model Comparison Chart -> {OUTPUT_DIR}/4_model_comparison.png")

    # Pick the winning model automatically by finding the row index with the highest F1-Score
    best_idx = results_df["F1-Score"].idxmax()
    best_model = results_df.loc[best_idx]
    print("\n" + "=" * 80)
    print(f"BEST PERFORMING MODEL: {best_model['Model']} "
          f"(Accuracy: {best_model['Accuracy']*100:.2f}%, F1-Score: {best_model['F1-Score']:.4f})")
    print("=" * 80)


# Standard Python entry point: runs main() only when you execute this file directly
if __name__ == "__main__":
    main()