import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
from src.evaluate import evaluate_bundle, metrics_table
from src.thresholds import validation_comparison
import os
from src.paths import DATA_DIR, OUTPUTS_DIR, NOTEBOOK_OUTPUTS_DIR, PROJECT_ROOT
from dashboard.pages import render_live_prediction, render_prediction_history, render_batch_prediction
from src.models import load_serving_bundle

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Cloud Resource Anomaly Detection",
    page_icon="☁️",
    layout="wide"
)

# ══════════════════════════════════════════════════════════════
# HELPERS — load files from YOUR actual paths
# ══════════════════════════════════════════════════════════════
@st.cache_data
def load_raw_data():
    # Your actual file is cloud_dataset.csv in data/
    path = DATA_DIR / 'cloud_dataset.csv'
    df = pd.read_csv(path)
    return df

@st.cache_resource
def load_models():
    """Load local experimental artifacts for the offline Model Results page only."""
    return load_serving_bundle()


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
st.sidebar.title("☁️ Cloud Anomaly Detection")
st.sidebar.markdown("**14,400 rows × 8 columns**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate to:", [
    "📊 Project Overview",
    "🔍 EDA",
    "⚙️ Preprocessing",
    "🤖 Model Results",
    "🎯 Live Prediction",
    "Batch Prediction",
    "Prediction History"
])

# Show existing saved figures in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("**Historical Saved Outputs**")
fig_dir = OUTPUTS_DIR / 'figures'
if os.path.exists(fig_dir):
    figs = [f for f in os.listdir(fig_dir) if f.endswith('.png')]
    for fig_name in figs:
        st.sidebar.caption(f"✅ {fig_name}")

# ══════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════
if page == "📊 Project Overview":
    st.title("☁️ Cloud Resource Usage — Anomaly Detection")
    st.markdown("**IT4092 Machine Learning Assignment Project 2025**")

    try:
        df = load_raw_data()

        # Auto-detect anomaly column
        anomaly_col = None
        for c in df.columns:
            if 'anomaly' in c.lower():
                anomaly_col = c
                break

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows",    f"{len(df):,}")
        col2.metric("Total Features", str(df.shape[1]))
        if anomaly_col:
            col3.metric("Anomaly Rows",  f"{df[anomaly_col].sum():,}")
            col4.metric("Anomaly Rate",  f"{df[anomaly_col].mean()*100:.1f}%")
        else:
            col3.metric("Anomaly Rows", "—")
            col4.metric("Anomaly Rate", "—")

    except Exception as e:
        st.warning(f"Could not load dataset: {e}")

    st.markdown("---")
    st.subheader("Problem Statement")
    st.write("""
    Cloud infrastructure resources — CPU, memory, disk, and network — can exhibit 
    abnormal usage patterns due to attacks, failures, or misconfigurations. 
    This project trains three ML models to automatically flag these anomalies.
    """)

    st.subheader("Dataset")
    st.write("""
    - **Source:** Repository dataset (collection provenance not documented)
    - **Size:** 14,400 rows × 8 columns
    - **Features:** CPU usage, memory, disk I/O, network traffic, User_ID, Workload_Type, and more  
    - **Target:** Binary anomaly label (0 = Normal, 1 = Anomaly)
    """)

    st.subheader("Models Used")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**🌲 Random Forest**\nEnsemble of 200 decision trees. Supervised. Handles non-linear relationships well.")
    with col2:
        st.success("**⚡ XGBoost**\nGradient boosting. Supervised. Best-in-class for tabular data competitions.")
    with col3:
        st.warning("**🔍 Isolation Forest**\nNovelty detection. Fitted on known-normal, unresampled training readings.")

    st.markdown("---")
    st.subheader("Project File Structure")
    st.code("""
cloud_anomaly_detection/
├── data/
│   └── cloud_dataset.csv            ← 14,400 × 8 raw data
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_models.ipynb
│   └── 04_evaluation.ipynb
│   └── outputs/
│       ├── figures/                 ← EDA plots from notebooks
│       └── results/                 ← FINAL_RESULTS.csv etc.
├── outputs/
│   ├── serving_bundle.pkl           ← matched models + fitted transforms
│   ├── preprocessed_data.pkl        ← historical artifact
│   ├── model_results.pkl            ← historical artifact
│   ├── figures/                     ← Historical model evaluation plots
│   └── results/
│       ├── model_summary.csv
│       └── model_comparison_detailed.csv
├── src/
│   ├── preprocess.py
│   ├── models.py
│   └── evaluate.py
├── report/
│   └── report.docx
├── app.py                           ← THIS FILE (Streamlit app)
└── requirements.txt
    """, language="")

# ══════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ══════════════════════════════════════════════════════════════
elif page == "🔍 EDA":
    st.title("Exploratory Data Analysis")

    try:
        df = load_raw_data()

        # Auto-detect column types
        anomaly_col = next((c for c in df.columns if 'anomaly' in c.lower()), None)
        num_cols    = df.select_dtypes(include=np.number).columns.tolist()
        if anomaly_col and anomaly_col in num_cols:
            num_cols.remove(anomaly_col)
        cat_cols = df.select_dtypes(include='object').columns.tolist()

        # ── Dataset preview ───────────────────────────────────
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.write(f"**Shape:** {df.shape}")
        col2.write(f"**Numeric cols:** {len(num_cols)}")
        col3.write(f"**Categorical cols:** {len(cat_cols)}")

        with st.expander("Full column list & dtypes"):
            st.write(df.dtypes.to_frame('dtype'))

        with st.expander("Missing values"):
            mv = df.isnull().sum()
            st.write(mv[mv > 0] if mv.sum() > 0 else "✅ No missing values found")

        with st.expander("Descriptive statistics"):
            st.write(df.describe().round(3))

        st.markdown("---")

        # ── Class distribution ────────────────────────────────
        if anomaly_col:
            st.subheader("Class Distribution")
            counts = df[anomaly_col].value_counts().sort_index()
            col1, col2 = st.columns([1, 2])
            with col1:
                st.write(f"Normal (0):  **{counts.get(0, 0)}** rows")
                st.write(f"Anomaly (1): **{counts.get(1, 0)}** rows")
                st.write(f"Anomaly rate: **{df[anomaly_col].mean()*100:.1f}%**")
            with col2:
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.bar(['Normal','Anomaly'], counts.values,
                       color=['#2196F3','#F44336'], edgecolor='black')
                ax.set_ylabel('Count')
                ax.set_title('Normal vs Anomaly')
                st.pyplot(fig)

        # ── Show existing saved figures ───────────────────────
        st.markdown("---")
        st.subheader("Historical Saved Figures")

        # Check both figure locations
        fig_dirs = [OUTPUTS_DIR / 'figures', NOTEBOOK_OUTPUTS_DIR / 'figures']
        all_figs = {}
        for d in fig_dirs:
            if os.path.exists(d):
                for f in os.listdir(d):
                    if f.endswith('.png'):
                        all_figs[f] = os.path.join(d, f)

        if all_figs:
            fig_names = sorted(all_figs.keys())
            selected_fig = st.selectbox("Select a saved figure to view:", fig_names)
            st.image(all_figs[selected_fig], use_column_width=True)
            st.caption(f"Saved at: `{all_figs[selected_fig]}`")
        else:
            st.info("No saved figures yet. Run the EDA notebook to generate them.")

        st.markdown("---")

        # ── Interactive plots ─────────────────────────────────
        st.subheader("Interactive Feature Explorer")

        if num_cols:
            sel_feat = st.selectbox("Select numeric feature:", num_cols)

            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(5, 3))
                df[sel_feat].hist(bins=30, ax=ax, color='steelblue', edgecolor='none')
                ax.set_title(f'{sel_feat} — Distribution')
                ax.set_xlabel(sel_feat)
                st.pyplot(fig)

            with col2:
                if anomaly_col:
                    fig, ax = plt.subplots(figsize=(5, 3))
                    for val, label, color in [(0,'Normal','steelblue'),(1,'Anomaly','crimson')]:
                        subset = df[df[anomaly_col]==val][sel_feat].dropna()
                        if len(subset) > 1:
                            subset.plot.kde(ax=ax, label=label, color=color)
                    ax.set_title(f'{sel_feat} — Normal vs Anomaly')
                    ax.legend()
                    st.pyplot(fig)

        # Correlation heatmap
        st.markdown("---")
        st.subheader("Correlation Heatmap")
        cols_for_corr = num_cols[:12]   # cap at 12 to stay readable
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df[cols_for_corr].corr(), annot=True, fmt='.2f',
                    cmap='coolwarm', center=0, ax=ax, linewidths=0.5)
        ax.set_title('Feature Correlation Matrix')
        plt.tight_layout()
        st.pyplot(fig)

        # Categorical columns
        if cat_cols:
            st.markdown("---")
            st.subheader("Categorical Columns")
            for col in cat_cols:
                with st.expander(f"{col} — value counts"):
                    st.write(df[col].value_counts())

    except Exception as e:
        st.error(f"Error loading data: {e}")

# ══════════════════════════════════════════════════════════════
# PAGE 3 — PREPROCESSING
# ══════════════════════════════════════════════════════════════
elif page == "⚙️ Preprocessing":
    st.title("Data Preprocessing Pipeline")

    steps = {
        "1. Chronological split": {"what": "70% training, 15% validation, 15% final test by timestamp.", "why": "Keep future readings out of training."},
        "2. Imputation": {"what": "Use medians fitted on the training partition only.", "why": "Avoid leakage from held-out readings."},
        "3. Feature engineering": {"what": "Five-reading rolling windows per user, temporal features and resource ratios.", "why": "Use current and earlier readings only."},
        "4. Categorical encoding": {"what": "Training-fitted OrdinalEncoder; unseen categories use -1.", "why": "Stable category codes across requests."},
        "5. Scaling": {"what": "StandardScaler fitted on numerical features only.", "why": "Do not scale categorical identifiers."},
        "6. Training-only resampling": {"what": "SMOTENC balances supervised training data only.", "why": "Preserve held-out class distribution and discrete categories."},
        "7. Serving": {"what": "The API and dashboard reuse the same saved transforms and models.", "why": "Avoid training-serving skew; history is request-local."},
    }

    for step, content in steps.items():
        with st.expander(step, expanded=False):
            st.write(f"**What was done:** {content['what']}")
            st.info(f"**Why:** {content['why']}")

    # Show pkl files that exist
    st.markdown("---")
    st.subheader("Generated Output Files")
    output_files = {
        'outputs/serving_bundle.pkl': 'Matched models, fitted transformations and validation results',
    }
    for path, desc in output_files.items():
        exists = (PROJECT_ROOT / path).exists()
        icon   = "✅" if exists else "❌"
        st.write(f"{icon} `{path}` — {desc}")

# ══════════════════════════════════════════════════════════════
# PAGE 4 — MODEL RESULTS
# ══════════════════════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.title("Model Validation Results")
    st.caption("Offline comparison of the local research bundle under its frozen F1 thresholds. This is not a live backend model/version check. Final holdout report is separate.")

    try:
        bundle = load_models()
        preprocessor = bundle["preprocessor"]
        feature_names = preprocessor["feature_order"]
        report = evaluate_bundle(bundle)
        results = {name: {**res, "model": bundle["models"][name]}
                   for name, res in report["models"].items()}
        summary = metrics_table(report)
        st.subheader("Summary Metrics Table")
        st.caption("Isolation Forest is fitted on known-normal training rows. Run python -m src.benchmark_models for validation comparisons with simple baselines and class-weighted models.")
        st.caption(f"{report['rows']:,} validation readings; {report['anomaly_count']:,} anomalies. "
                   "Metrics use frozen thresholds selected on validation data.")
        st.dataframe(summary.round(4), use_container_width=True)
        st.subheader("Threshold trade-offs (validation only)")
        st.caption("The F1 policy is active. The cost example (false negative = 5, false positive = 1) is illustrative, not deployed.")
        comparison = validation_comparison(bundle)
        st.dataframe(comparison[["model", "rule", "threshold", "precision", "recall", "f1", "fp", "fn", "cost"]].round(4), use_container_width=True)
        st.caption("Higher is better for accuracy, balanced accuracy, precision, recall, F1, "
                   "specificity, ROC-AUC, PR-AUC and average precision. Lower is better for error rates. "
                   "PR-AUC is trapezoidal area; average precision uses recall-weighted precision.")
        st.download_button("⬇️ Download validation metrics as CSV", summary.to_csv(),
                           "validation_metrics.csv", "text/csv")
        st.markdown("---")
        st.subheader("Validation Curves")
        col1, col2 = st.columns(2)
        colors = ['#2196F3', '#FF5722', '#4CAF50']
        with col1:
            fig, ax = plt.subplots(figsize=(5, 4))
            for (name, res), color in zip(results.items(), colors):
                curve = res['roc_curve']
                ax.plot(curve['fpr'], curve['tpr'], color=color, lw=2,
                        label=f"{name} (AUC={res['metrics']['roc_auc']:.3f})")
            ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random baseline')
            ax.set(xlabel='False positive rate', ylabel='True positive rate', title='ROC curves')
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(5, 4))
            for (name, res), color in zip(results.items(), colors):
                curve = res['pr_curve']
                ax.plot(curve['recall'], curve['precision'], color=color, lw=2,
                        label=f"{name} (AP={res['metrics']['average_precision']:.3f})")
            ax.axhline(report['anomaly_prevalence'], color='black', linestyle='--', lw=1,
                       label='Anomaly prevalence')
            ax.set(xlabel='Recall', ylabel='Precision', title='Precision–recall curves')
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Confusion Matrix")
        sel = st.selectbox("Confusion matrix for:", list(results.keys()))
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay(np.asarray(results[sel]['confusion_matrix']),
                               display_labels=['Normal', 'Anomaly']).plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(sel)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Detailed Classification Reports")
        for name, res in results.items():
            with st.expander(f"{name} — full report"):
                st.dataframe(pd.DataFrame(res['classification_report']).T.round(3), use_container_width=True)

        # Feature importance
        if 'Random Forest' in results:
            rf_model = results['Random Forest'].get('model')
            if rf_model and feature_names and hasattr(rf_model, 'feature_importances_'):
                st.markdown("---")
                st.subheader("Random Forest — Feature Importance")
                imp = pd.Series(rf_model.feature_importances_,
                                index=feature_names).nlargest(15).sort_values()
                fig, ax = plt.subplots(figsize=(8, 5))
                imp.plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
                ax.set_title('Top Features by Importance')
                ax.set_xlabel('Importance Score')
                plt.tight_layout()
                st.pyplot(fig)

    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.info("Restore the trusted serving bundle or run python -m src.build_serving_bundle.")

# ══════════════════════════════════════════════════════════════
# PAGE 5 — LIVE PREDICTION
# ══════════════════════════════════════════════════════════════
elif page == "🎯 Live Prediction":
    render_live_prediction()

elif page == "Prediction History":
    render_prediction_history()


elif page == "Batch Prediction":
    render_batch_prediction()
