# Project Title
Cloud Resource Usage Anomaly Detection

# Short Description
This project detects abnormal cloud resource usage patterns using machine learning models and provides an interactive Streamlit dashboard for analysis, model comparison, and live prediction.

# Features
- Exploratory Data Analysis (EDA) for cloud usage metrics.
- Data preprocessing workflow with encoded categorical features.
- Multiple anomaly detection models:
  - Random Forest (supervised)
  - XGBoost (supervised)
  - Isolation Forest (unsupervised)
- Model evaluation with ROC-AUC and classification metrics.
- Interactive Streamlit application for:
  - Project overview
  - EDA visualization
  - Model performance comparison
  - Live prediction

# Tech Stack
- Python 3.10+
- Pandas, NumPy, SciPy
- Scikit-learn, XGBoost, Imbalanced-learn
- Matplotlib, Seaborn, Plotly
- Streamlit
- Jupyter Notebook

# Screenshots (Optional)
Add screenshots to this section, for example:
- Dashboard Home
- Model Comparison View
- Live Prediction View

# Installation / Setup Instructions
## 1) Clone or open the project
Open this folder in VS Code:

`ML cloud group`

## 2) Create and activate a virtual environment
Windows PowerShell:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3) Install dependencies
This project currently stores dependencies in `requirements.txr`.

```bash
pip install --upgrade pip
pip install -r requirements.txr
```

## 4) (Optional) Run notebooks
```bash
jupyter notebook
```

Then run notebooks in order:
1. `notebooks/01_eda.ipynb`
2. `notebooks/02_preprocessing.ipynb`
3. `notebooks/03_models.ipynb`
4. `notebooks/04_evaluation.ipynb`

This ensures artifacts such as `outputs/preprocessed_data.pkl` and `outputs/model_results.pkl` are available.

# Usage (How To Use The System)
## Run the Streamlit app
From the project root:

```bash
streamlit run app.py
```

## View the app
- Streamlit prints a local URL, usually:
  - `http://localhost:8501`
- Open it in your browser.

## In-app navigation
- Project Overview
- EDA
- Preprocessing
- Model Results
- Live Prediction

# Project Structure (Optional)
```text
ML cloud group/
├── app.py
├── requirements.txr
├── data/
│   └── cloud_dataset.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_models.ipynb
│   ├── 04_evaluation.ipynb
│   └── outputs/
│       ├── figures/
│       └── results/
├── outputs/
│   ├── figures/
│   └── results/
├── report/
└── src/
    ├── preprocess.py
    ├── models.py
    └── evaluate.py
```

# Your Contribution / Role
Suggested section (edit to match your exact role):
- Prepared and cleaned cloud usage data for anomaly detection.
- Built and evaluated multiple ML models.
- Compared model performance and documented findings.
- Developed an interactive Streamlit interface for demonstration.

# Future Improvements
- Add model explainability (for example, SHAP feature importance).
- Add model/version tracking with MLflow.
- Add automated training and CI checks.
- Improve handling of class imbalance with more sampling strategies.
- Add deployment options (Docker, cloud hosting).

# License (Optional)
If this is a class/team project and no license is chosen yet, add one later.
Example:

`MIT License`