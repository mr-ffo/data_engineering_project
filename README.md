# DTS 204 – Data Engineering Lab Assessment: Student Performance Pipeline

An end-to-end Python Data Engineering and Machine Learning classification pipeline built on the **UCI Student Performance Dataset (Portuguese Secondary School Students)**.

- **Author:** Folarin Favour Olaoluwapo
- **Course:** DTS 204 – Data Engineering (Miva Open University)
- **Environment:** Pop!_OS Linux | Python 3 | Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn

---

## 1. Pipeline Architecture

1. **Exploratory Data Analysis (EDA):** Loads 654 records across 33 academic, demographic, and social attributes; inspects schema types, missing values, duplicates, and statistical distributions.
2. **Data Cleaning:** Removes duplicate records (`654 -> 649` unique records), imputes missing numerical features (`age`, `absences`) using the median, imputes missing categorical features (`Mjob`, `guardian`) using the mode, and caps extreme outliers in `absences` and `G3` via the Interquartile Range (`1.5 * IQR`) method.
3. **Feature Engineering:**
   - `Pass_Fail`: Binary target (`1` if `G3 >= 10`, `0` if `G3 < 10`).
   - `Grade_Category`: Categorizes final grades into `Low` (`0–9`), `Medium` (`10–14`), and `High` (`15–20`).
   - `Attendance_Status`: Maps absence counts into `Regular` (`<= 6`) vs. `Irregular` (`> 6`).
   - `Study_Load`: Composite feature combining weekly study time and past failures: `(2.0 * studytime) - (1.5 * failures)`.
4. **Data Transformation:** Prevents target leakage by excluding `G3` and `Grade_Category` from predictor matrix `X`; applies `LabelEncoder` to 14 binary categorical features, One-Hot Encoding (`pd.get_dummies`) to 4 multi-class nominal features, and `StandardScaler` across 16 numerical features (final matrix: `649 x 43`).
5. **Model Training & Comparison:** Evaluates **Logistic Regression**, **Decision Tree**, and **Random Forest** on a stratified 70% training (`454` samples) / 30% testing (`195` samples) split.

---

## 2. Visual Analytics & Pipeline Outputs

### Step 1: Exploratory Data Analysis
![EDA Relationships](outputs/1_eda_relationships.png)

### Step 2: Outlier Detection & IQR Capping
![Outlier Boxplots](outputs/2_outlier_boxplots.png)

### Step 5: Confusion Matrices (30% Test Split)
![Confusion Matrices](outputs/3_confusion_matrices.png)

### Step 5: Model Performance vs. Computational Complexity
![Model Comparison](outputs/4_model_comparison.png)

---

## 3. Comparative Model Results

| Model | Accuracy | Precision | Recall | F1-Score | Train Time (ms) | Predict Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 91.79% | 0.9554 | 0.9434 | 0.9494 | 21.45 ms | 2.61 ms |
| **Decision Tree** | 87.18% | 0.9467 | 0.8931 | 0.9191 | 8.57 ms | 2.55 ms |
| **Random Forest (Best)** | **93.85%** | **0.9509** | **0.9748** | **0.9627** | 331.40 ms | 14.16 ms |

---

## 4. How to Run Locally

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python3 student_performance_pipeline.py
