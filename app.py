import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                              roc_curve, roc_auc_score, accuracy_score,
                              precision_score, recall_score, f1_score)
import os, warnings
from src.paths import DATA_DIR, OUTPUTS_DIR, NOTEBOOK_OUTPUTS_DIR, PROJECT_ROOT
warnings.filterwarnings('ignore')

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
    """
    Loads preprocessed_data.pkl from outputs/
    Tries to also load model_results.pkl — if it doesn't exist yet,
    re-trains models on the spot from preprocessed_data.pkl
    """
    pkl_path = OUTPUTS_DIR / 'preprocessed_data.pkl'
    if not os.path.exists(pkl_path):
        st.error("outputs/preprocessed_data.pkl not found. Run notebook 02 first.")
        st.stop()

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    # Support both dict-based and tuple/list-based saved formats
    if isinstance(data, dict):
        required = ['X_train', 'X_test', 'y_train', 'y_test', 'scaler']
        missing = [k for k in required if k not in data]
        if missing:
            st.error(f"Invalid preprocessed_data.pkl format. Missing keys: {missing}")
            st.stop()

        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train']
        y_test = data['y_test']
        scaler = data['scaler']
        feature_names = data.get('feature_names')
    elif isinstance(data, (list, tuple)):
        if len(data) == 6:
            X_train, X_test, y_train, y_test, scaler, feature_names = data
        elif len(data) == 5:
            X_train, X_test, y_train, y_test, scaler = data
            feature_names = None
        else:
            st.error(f"Unexpected pickle format: {len(data)} items")
            st.stop()
    else:
        st.error(f"Unsupported preprocessed_data.pkl type: {type(data).__name__}")
        st.stop()

    # Derive feature names if they are not explicitly saved
    if feature_names is None:
        if hasattr(X_train, 'columns'):
            feature_names = list(X_train.columns)
        elif hasattr(scaler, 'feature_names_in_'):
            feature_names = list(scaler.feature_names_in_)

    # Load encoders if they exist
    encoders = {}
    for enc_file in os.listdir(OUTPUTS_DIR):
        if enc_file.startswith('encoder_') and enc_file.endswith('.pkl'):
            col_name = enc_file.replace('encoder_','').replace('.pkl','')
            with open(OUTPUTS_DIR / enc_file, 'rb') as f:
                encoders[col_name] = pickle.load(f)

    # Load or re-train model results
    results_path = OUTPUTS_DIR / 'model_results.pkl'
    if os.path.exists(results_path):
        with open(results_path, 'rb') as f:
            results = pickle.load(f)
    else:
        # Re-train if pkl not saved yet
        results = retrain_models(X_train, X_test, y_train, y_test)
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)

    return X_train, X_test, y_train, y_test, scaler, feature_names, encoders, results

def retrain_models(X_train, X_test, y_train, y_test):
    """Fallback: re-train all 3 models if results pkl missing."""
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from xgboost import XGBClassifier

    results = {}

    rf = RandomForestClassifier(n_estimators=200, max_depth=15,
                                 random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    results['Random Forest'] = {
        'preds': rf_preds, 'proba': rf_proba,
        'auc': roc_auc_score(y_test, rf_proba), 'model': rf
    }

    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                          eval_metric='logloss', random_state=42,
                          n_jobs=-1, verbosity=0)
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    results['XGBoost'] = {
        'preds': xgb_preds, 'proba': xgb_proba,
        'auc': roc_auc_score(y_test, xgb_proba), 'model': xgb
    }

    X_train_normal = X_train[y_train == 0]
    iso = IsolationForest(n_estimators=200, contamination=0.1,
                           random_state=42, n_jobs=-1)
    iso.fit(X_train_normal)
    iso_raw   = iso.predict(X_test)
    iso_preds = np.where(iso_raw == -1, 1, 0)
    iso_score = iso.decision_function(X_test)
    iso_proba = 1 - (iso_score - iso_score.min()) / (iso_score.max() - iso_score.min() + 1e-9)
    results['Isolation Forest'] = {
        'preds': iso_preds, 'proba': iso_proba,
        'auc': roc_auc_score(y_test, iso_proba), 'model': iso
    }

    return results


def align_slider_value(min_val, max_val, default_val, step):
    """Return a slider default that is exactly reachable given min/max/step."""
    if step <= 0:
        return float(default_val)

    ticks = round((default_val - min_val) / step)
    aligned = min_val + ticks * step
    aligned = min(max(aligned, min_val), max_val)
    return float(aligned)

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
st.sidebar.title("☁️ Cloud Anomaly Detection")
st.sidebar.markdown("**109 rows × 16 features**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate to:", [
    "📊 Project Overview",
    "🔍 EDA",
    "⚙️ Preprocessing",
    "🤖 Model Results",
    "🎯 Live Prediction"
])

# Show existing saved figures in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("**Saved Outputs**")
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
    - **Source:** Kaggle — Cloud Resource Usage Dataset for Anomaly Detection  
    - **Size:** 109 rows × 16 features  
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
        st.warning("**🔍 Isolation Forest**\nUnsupervised. Trained on normal data only. Realistic for real-world deployment.")

    st.markdown("---")
    st.subheader("Project File Structure")
    st.code("""
cloud_anomaly_detection/
├── data/
│   └── cloud_dataset.csv            ← 109 × 16 raw data
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_models.ipynb
│   └── 04_evaluation.ipynb
│   └── outputs/
│       ├── figures/                 ← EDA plots from notebooks
│       └── results/                 ← FINAL_RESULTS.csv etc.
├── outputs/
│   ├── preprocessed_data.pkl        ← X_train/test + scaler
│   ├── model_results.pkl            ← All 3 trained models
│   ├── encoder_User_ID.pkl
│   ├── encoder_Workload_Type.pkl
│   ├── figures/                     ← Model evaluation plots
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
        st.subheader("Saved EDA Figures from Notebooks")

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
        "1. Load Dataset": {
            "what": "Loaded `data/cloud_dataset.csv` — 109 rows × 16 columns.",
            "why":  "Single CSV — no merging required."
        },
        "2. Handle Missing Values": {
            "what": "Checked all columns. Filled numeric nulls with column median.",
            "why":  "Median is robust to outliers — better than mean for skewed cloud metrics."
        },
        "3. Remove Duplicates": {
            "what": "Applied `drop_duplicates()` to remove identical rows.",
            "why":  "Duplicates bias model training and inflate evaluation metrics."
        },
        "4. Encode Categorical Columns": {
            "what": "Applied `LabelEncoder` to `User_ID` and `Workload_Type`. Saved encoders as `encoder_User_ID.pkl` and `encoder_Workload_Type.pkl`.",
            "why":  "ML models require numeric input. Encoders saved so live prediction can match training encoding."
        },
        "5. Feature Engineering": {
            "what": "Added: `cpu_mem_ratio` (CPU/Memory), `net_disk_ratio` (Network/Disk). Rolling mean/std if timestamp present. Hour and day features.",
            "why":  "Ratios reveal resource contention — a high CPU:memory ratio may indicate an attack even if raw values look normal."
        },
        "6. Standardization": {
            "what": "Applied `StandardScaler` → all features scaled to mean=0, std=1.",
            "why":  "CPU (%) and network traffic (MB/s) are on very different scales — without scaling, large-valued features dominate."
        },
        "7. SMOTE Oversampling": {
            "what": "Generated synthetic minority samples to balance classes to 50/50.",
            "why":  "With only 109 rows and few anomalies, models would overfit to the majority class without balancing."
        },
        "8. Train/Test Split": {
            "what": "80% training, 20% testing, stratified split.",
            "why":  "Stratification ensures both splits have the same anomaly proportion."
        }
    }

    for step, content in steps.items():
        with st.expander(step, expanded=False):
            st.write(f"**What was done:** {content['what']}")
            st.info(f"**Why:** {content['why']}")

    # Show pkl files that exist
    st.markdown("---")
    st.subheader("Generated Output Files")
    output_files = {
        'outputs/preprocessed_data.pkl':    'X_train, X_test, y_train, y_test, scaler, feature_names',
        'outputs/encoder_User_ID.pkl':       'LabelEncoder for User_ID column',
        'outputs/encoder_Workload_Type.pkl': 'LabelEncoder for Workload_Type column',
        'outputs/model_results.pkl':         'All 3 trained model objects + predictions',
    }
    for path, desc in output_files.items():
        exists = (PROJECT_ROOT / path).exists()
        icon   = "✅" if exists else "❌"
        st.write(f"{icon} `{path}` — {desc}")

# ══════════════════════════════════════════════════════════════
# PAGE 4 — MODEL RESULTS
# ══════════════════════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.title("Model Performance Results")

    try:
        X_train, X_test, y_train, y_test, scaler, feature_names, encoders, results = load_models()

        # Build summary table
        rows = []
        for name, res in results.items():
            rows.append({
                'Model':     name,
                'Accuracy':  round(accuracy_score (y_test, res['preds']), 4),
                'Precision': round(precision_score(y_test, res['preds'], zero_division=0), 4),
                'Recall':    round(recall_score   (y_test, res['preds']), 4),
                'F1 Score':  round(f1_score        (y_test, res['preds']), 4),
                'AUC-ROC':   round(res['auc'], 4)
            })
        summary = pd.DataFrame(rows).set_index('Model')

        st.subheader("Summary Metrics Table")
        st.dataframe(
            summary.style.highlight_max(color='#c6f4d6', axis=0)
                         .highlight_min(color='#ffd6d6', axis=0),
            use_container_width=True
        )
        st.caption("🟢 Green = best per column   🔴 Red = lowest per column")

        # Download results
        csv = summary.to_csv()
        st.download_button("⬇️ Download results as CSV", csv,
                           "model_results.csv", "text/csv")

        st.markdown("---")

        # Show saved output figures first
        saved_figs = {
            'ROC Curves':          'outputs/figures/roc_curves.png',
            'Confusion Matrices':  'outputs/figures/confusion_matrices.png',
            'Model Comparison':    'outputs/figures/model_comparison.png',
            'Feature Importance':  'outputs/figures/rf_feature_importance.png',
        }
        existing = {k: str(PROJECT_ROOT / v) for k, v in saved_figs.items() if (PROJECT_ROOT / v).exists()}

        if existing:
            st.subheader("Saved Evaluation Figures")
            tabs = st.tabs(list(existing.keys()))
            for tab, (name, path) in zip(tabs, existing.items()):
                with tab:
                    st.image(path, use_column_width=True)

        st.markdown("---")
        st.subheader("Live Evaluation Charts")

        col1, col2 = st.columns(2)
        with col1:
            st.write("**ROC Curves**")
            fig, ax = plt.subplots(figsize=(5, 4))
            colors = ['#2196F3','#FF5722','#4CAF50']
            for (name, res), color in zip(results.items(), colors):
                fpr, tpr, _ = roc_curve(y_test, res['proba'])
                ax.plot(fpr, tpr, color=color, lw=2,
                        label=f"{name} (AUC={res['auc']:.3f})")
            ax.plot([0,1],[0,1],'k--', lw=1, label='Random baseline')
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.legend(fontsize=8)
            ax.set_title('ROC Curves')
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            sel = st.selectbox("Confusion matrix for:", list(results.keys()))
            fig, ax = plt.subplots(figsize=(4, 4))
            cm = confusion_matrix(y_test, results[sel]['preds'])
            ConfusionMatrixDisplay(cm, display_labels=['Normal','Anomaly']).plot(
                ax=ax, colorbar=False, cmap='Blues')
            ax.set_title(sel)
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("---")

        # Per-model detail
        st.subheader("Detailed Classification Reports")
        for name, res in results.items():
            with st.expander(f"{name} — full report"):
                from sklearn.metrics import classification_report
                report = classification_report(
                    y_test, res['preds'],
                    target_names=['Normal','Anomaly'],
                    output_dict=True
                )
                st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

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

        # Also show saved results CSVs
        result_csvs = [
            'outputs/results/model_summary.csv',
            'outputs/results/model_comparison_detailed.csv',
            'notebooks/outputs/results/FINAL_RESULTS.csv',
            'notebooks/outputs/results/FINAL_OFFICIAL_RESULTS.csv',
        ]
        existing_csvs = [PROJECT_ROOT / p for p in result_csvs if (PROJECT_ROOT / p).exists()]
        if existing_csvs:
            st.markdown("---")
            st.subheader("Saved Results CSVs")
            for path in existing_csvs:
                with st.expander(f"📄 {os.path.basename(path)}"):
                    st.dataframe(pd.read_csv(path), use_container_width=True)

    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.info("Make sure you've run notebooks 02 and 03 to generate the pkl files in outputs/")

# ══════════════════════════════════════════════════════════════
# PAGE 5 — LIVE PREDICTION
# ══════════════════════════════════════════════════════════════
elif page == "🎯 Live Prediction":
    st.title("🎯 Live Cloud Anomaly Predictor")
    st.write("Adjust the sliders to simulate cloud resource readings and get instant predictions.")

    try:
        X_train, X_test, y_train, y_test, scaler, feature_names, encoders, results = load_models()
        df_sample = load_raw_data()

        # Auto-detect numeric feature ranges from actual data
        anomaly_col = next((c for c in df_sample.columns if 'anomaly' in c.lower()), None)
        num_cols = df_sample.select_dtypes(include=np.number).columns.tolist()
        if anomaly_col in num_cols:
            num_cols.remove(anomaly_col)

        # Core resource columns — detect from actual columns
        resource_keys = ['cpu','memory','mem','disk','network','net','io',
                         'bandwidth','latency','throughput','packets']
        resource_cols = [c for c in num_cols
                         if any(k in c.lower() for k in resource_keys)]
        other_num = [c for c in num_cols if c not in resource_cols]

        st.subheader("Resource Metrics")
        user_inputs = {}

        # Create sliders for resource columns
        col1, col2 = st.columns(2)
        for i, col in enumerate(resource_cols[:8]):
            col_min  = float(df_sample[col].min())
            col_max  = float(df_sample[col].max())
            col_mean = float(df_sample[col].mean())
            rng      = col_max - col_min if col_max > col_min else 1.0
            step     = round(rng / 100, 4)
            slider_default = align_slider_value(col_min, col_max, col_mean, step)
            target_col = col1 if i % 2 == 0 else col2
            user_inputs[col] = target_col.slider(
                f"{col}", col_min, col_max, slider_default, step
            )

        if other_num:
            st.subheader("Other Numeric Features")
            with st.expander("Show/hide additional inputs"):
                cols3 = st.columns(3)
                for i, col in enumerate(other_num[:9]):
                    col_min  = float(df_sample[col].min())
                    col_max  = float(df_sample[col].max())
                    col_mean = float(df_sample[col].mean())
                    rng      = col_max - col_min if col_max > col_min else 1.0
                    step     = round(rng / 100, 4)
                    slider_default = align_slider_value(col_min, col_max, col_mean, step)
                    user_inputs[col] = cols3[i % 3].slider(
                        col, col_min, col_max, slider_default, step,
                        key=f"other_{col}"
                    )

        # Categorical inputs using saved encoders
        cat_cols = df_sample.select_dtypes(include='object').columns.tolist()
        if cat_cols:
            st.subheader("Categorical Features")
            cat_col1, cat_col2 = st.columns(2)
            for i, col in enumerate(cat_cols):
                options = df_sample[col].dropna().unique().tolist()
                target  = cat_col1 if i % 2 == 0 else cat_col2
                chosen  = target.selectbox(f"{col}", options, key=f"cat_{col}")
                if col in encoders:
                    try:
                        user_inputs[col] = int(encoders[col].transform([chosen])[0])
                    except:
                        user_inputs[col] = 0
                else:
                    user_inputs[col] = 0

        st.markdown("---")

        if st.button("🔍 Predict Anomaly", type="primary", use_container_width=True):

            # Build feature vector in correct order
            if feature_names:
                row = {}
                for feat in feature_names:
                    if feat in user_inputs:
                        row[feat] = user_inputs[feat]
                    else:
                        # Engineered features — approximate from inputs
                        base = feat.replace('_roll_mean','').replace('_roll_std','').replace('_diff','')
                        row[feat] = user_inputs.get(base, 0.0)
                X_input = pd.DataFrame([row])[feature_names]
            else:
                X_input = pd.DataFrame([user_inputs])

            # Scale
            try:
                X_scaled = scaler.transform(X_input)
            except Exception as e:
                # Column mismatch — fill missing with 0
                st.warning(f"Scaling adjustment needed: {e}")
                X_input_aligned = pd.DataFrame(
                    np.zeros((1, len(scaler.mean_))),
                    columns=feature_names or X_input.columns
                )
                for col in X_input.columns:
                    if col in X_input_aligned.columns:
                        X_input_aligned[col] = X_input[col].values
                X_scaled = scaler.transform(X_input_aligned)

            # Predictions
            st.subheader("Prediction Results")
            pred_cols = st.columns(3)
            vote_count = 0

            for i, (name, res) in enumerate(results.items()):
                model = res['model']
                if name == 'Isolation Forest':
                    raw_pred  = model.predict(X_scaled)
                    pred      = 1 if raw_pred[0] == -1 else 0
                    score_val = model.decision_function(X_scaled)[0]
                    conf_str  = f"Decision score: `{score_val:.4f}`"
                    proba_display = None
                else:
                    pred          = model.predict(X_scaled)[0]
                    proba_val     = float(model.predict_proba(X_scaled)[0][1])
                    conf_str      = f"Anomaly probability: **{proba_val*100:.1f}%**"
                    proba_display = proba_val

                if pred == 1:
                    vote_count += 1

                with pred_cols[i]:
                    if pred == 1:
                        st.error(f"**{name}**\n\n### 🚨 ANOMALY\n\n{conf_str}")
                        if proba_display:
                            st.progress(proba_display)
                    else:
                        st.success(f"**{name}**\n\n### ✅ NORMAL\n\n{conf_str}")
                        if proba_display:
                            st.progress(proba_display)

            # Consensus
            st.markdown("---")
            if vote_count >= 2:
                st.error(f"### 🚨 CONSENSUS: ANOMALY ({vote_count}/3 models agree)")
                st.write("**Recommended action:** Investigate immediately — check process list, network logs, and disk activity.")
            elif vote_count == 1:
                st.warning(f"### ⚠️ UNCERTAIN: 1/3 models flagged anomaly — monitor closely")
            else:
                st.success(f"### ✅ CONSENSUS: NORMAL (0/3 models flagged anomaly)")

    except Exception as e:
        st.error(f"Error in live prediction: {e}")
        st.info("Ensure outputs/preprocessed_data.pkl exists by running notebook 02.")