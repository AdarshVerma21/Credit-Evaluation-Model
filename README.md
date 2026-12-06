# Credit Evaluation Model

End-to-end supervised machine learning pipeline and Streamlit web application for binary loan approval prediction using feature engineering, comparative classifier benchmarking, and Gaussian Naive Bayes inference.

---

## Architecture

```mermaid
flowchart LR
    A["Applicant Dataset (loan_approval_data.csv)"] --> B["Imputation & Cleaning (SimpleImputer)"]
    B --> C["Encoding (LabelEncoder & OneHotEncoder)"]
    C --> D["Feature Engineering (DTI_Ratio_sq, Credit_Score_sq, Applicant_Income_Log)"]
    D --> E["Standardization (StandardScaler)"]
    E --> F["Model Benchmarking (LogisticRegression, KNN, GaussianNB)"]
    F --> G["Streamlit Inference App (app.py · GaussianNB)"]
```

---

## Tech Stack

- **Machine Learning:** `scikit-learn` (`GaussianNB`, `LogisticRegression`, `KNeighborsClassifier`, `StandardScaler`, `SimpleImputer`, `LabelEncoder`, `OneHotEncoder`)
- **Data Processing:** `pandas`, `numpy`
- **Web Application:** `streamlit` (`app.py`)
- **Exploratory Visualization:** `matplotlib`, `seaborn` (`credit_wise.py`)

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/AdarshVerma21/Credit-Evaluation-Model.git
cd Credit-Evaluation-Model
pip install -r requirements.txt
```

*(Optional for running the EDA plots in `credit_wise.py`: `pip install matplotlib seaborn`)*

### 2. Run the Streamlit Web App

```bash
streamlit run app.py
```

### 3. Run the Model Comparison Pipeline

```bash
python credit_wise.py
```

### Repository Structure

```text
Credit-Evaluation-Model/
├── app.py                   # Interactive Streamlit loan approval prediction app (GaussianNB)
├── credit_wise.py           # EDA, preprocessing, feature engineering & model evaluation script
├── loan_approval_data.csv   # Applicant dataset (financial, credit & categorical features)
├── requirements.txt         # Runtime dependencies (streamlit, pandas, numpy, scikit-learn)
└── README.md
```
