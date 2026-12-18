import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
PROCESSED_DIR = PROJECT_DIR / "processed"

# --------------------------------------------------
# 2. Dashboard styling
# --------------------------------------------------
st.markdown(
    """
    <style>
        .stApp { background: #0b1120; color: #e5e7eb; }
        [data-testid="stHeader"] { background: rgba(11, 17, 32, .95); }
        .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px; }
        h1, h2, h3 { color: #f8fafc; }
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #172554, #172033);
            border: 1px solid #263859; padding: 16px 18px; border-radius: 14px;
        }
        [data-testid="stMetricLabel"] { color: #a5b4fc; }
        [data-testid="stMetricValue"] { color: #f8fafc; }
        div[data-testid="stFileUploader"] {
            background: #111b2e; border: 1px dashed #3b82f6;
            border-radius: 12px; padding: 14px;
        }
        div[data-testid="stDataFrame"] { border: 1px solid #263859; border-radius: 10px; overflow: hidden; }
        div.stButton > button, div.stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            background: #2563eb; color: white; border: 0; border-radius: 9px;
            padding: .55rem 1rem; font-weight: 600;
        }
        div.stButton > button:hover, div.stDownloadButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background: #1d4ed8; color: white; border: 0;
        }
        hr { border-color: #263859; }
        .dashboard-subtitle { color: #94a3b8; font-size: 1rem; margin-top: -.4rem; }
        .hero {
            background: linear-gradient(120deg, #172554, #111827);
            border: 1px solid #263859; border-radius: 18px;
            padding: 25px 30px; margin-bottom: 20px;
        }
        .hero-kicker { color: #60a5fa; font-size: .8rem; font-weight: 700;
            letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 8px; }
        .hero h1 { margin: 0; color: #f8fafc; }
        .hero p { color: #cbd5e1; margin: 10px 0 0; }
        [data-testid="stTabs"] button { color: #cbd5e1; }
        [data-testid="stTabs"] button[aria-selected="true"] { color: #93c5fd; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 3. Load saved model artifacts
# --------------------------------------------------
@st.cache_resource
def load_model_artifacts():
    model = joblib.load(MODEL_DIR / "random_forest_fraud_model.pkl")
    feature_columns = joblib.load(MODEL_DIR / "fraud_feature_columns.pkl")
    with open(MODEL_DIR / "fraud_model_config.json", "r", encoding="utf-8") as file:
        config = json.load(file)
    return model, feature_columns, config


try:
    model, feature_columns, config = load_model_artifacts()
    threshold = float(config["threshold"])
except Exception as exc:
    st.error(f"Could not load the fraud model artifacts: {exc}")
    st.info("Confirm that the models folder is beside app.py and contains the required model, feature, and config files.")
    st.stop()

# --------------------------------------------------
# 4. Header and model summary
# --------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Financial Risk Intelligence</div>
        <h1>Transaction Fraud Detection</h1>
        <p>AI-powered transaction monitoring, fraud probability scoring, and risk review.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
# Risk band helper shared by batch and single-transaction scoring.
def risk_level_for(probability):
    if probability < 0.05:
        return "Low"
    if probability < threshold:
        return "Medium"
    return "High"


def score_transactions(input_df):
    X = input_df[feature_columns].copy().apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Some required feature values are missing or non-numeric.")
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    results = input_df.copy()
    results["Fraud_Probability"] = probabilities
    results["Predicted_Fraud"] = predictions
    results["Risk_Level"] = [risk_level_for(p) for p in probabilities]
    return results


# --------------------------------------------------
# 5. Main navigation
# --------------------------------------------------
tab_dashboard, tab_batch, tab_single, tab_details = st.tabs(
    ["Dashboard", "Batch Assessment", "Single Transaction", "Model Details"]
)

# --------------------------------------------------
# Dashboard: uploaded data analysis
# --------------------------------------------------
with tab_dashboard:
    st.header("Uploaded File Data Analysis")
    st.write(
        "Upload a transaction CSV to inspect its structure and data quality. "
        "This analysis does not run fraud predictions; use Batch Assessment for scoring."
    )

    analysis_file = st.file_uploader(
        "Choose a CSV file for data analysis",
        type=["csv"],
        key="dashboard_analysis_csv",
    )

    if analysis_file is not None:
        try:
            analysis_df = pd.read_csv(analysis_file)
            if analysis_df.empty:
                st.warning("The uploaded CSV contains no rows.")
            else:
                st.subheader("Dataset Overview")
                a1, a2, a3 = st.columns(3)
                a1.metric("Rows", f"{len(analysis_df):,}")
                a2.metric("Columns", f"{len(analysis_df.columns):,}")
                a3.metric("Duplicate Rows", f"{int(analysis_df.duplicated().sum()):,}")

                st.subheader("Data Quality")
                missing_summary = pd.DataFrame({
                    "Column": analysis_df.columns,
                    "Missing Values": analysis_df.isna().sum().values,
                    "Missing (%)": (analysis_df.isna().mean().values * 100).round(2),
                    "Data Type": analysis_df.dtypes.astype(str).values,
                })
                missing_summary = missing_summary.sort_values(
                    ["Missing Values", "Column"], ascending=[False, True]
                )

                # Visualize missingness first; retain the detail table for inspection.
                missing_plot_data = missing_summary[missing_summary["Missing Values"] > 0].head(20)
                if not missing_plot_data.empty:
                    fig, ax = plt.subplots(figsize=(10, max(3.2, 0.34 * len(missing_plot_data))))
                    fig.patch.set_facecolor("#111827")
                    ax.set_facecolor("#111827")
                    bars = ax.barh(
                        missing_plot_data["Column"].astype(str)[::-1],
                        missing_plot_data["Missing (%)"][::-1],
                        color="#8b5cf6",
                    )
                    ax.set_title("Columns with Missing Values (Top 20)", color="#f3f4f6", loc="left", pad=12)
                    ax.set_xlabel("Missing values (%)", color="#cbd5e1")
                    ax.tick_params(colors="#cbd5e1")
                    ax.grid(axis="x", color="#374151", linestyle="--", alpha=0.6)
                    ax.set_axisbelow(True)
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    ax.bar_label(bars, fmt="%.1f%%", padding=3, color="#e5e7eb", fontsize=8)
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.success("No missing values were found in this file.")

                with st.expander("View detailed data-quality table"):
                    st.dataframe(missing_summary, use_container_width=True, hide_index=True)

                if "Class" in analysis_df.columns:
                    st.subheader("Target Class Distribution")
                    class_counts = analysis_df["Class"].value_counts(dropna=False).sort_index()
                    class_labels = [
                        "Fraud (1)" if value == 1 else "Legitimate (0)" if value == 0 else str(value)
                        for value in class_counts.index
                    ]
                    class_left, class_right = st.columns([1, 1])
                    with class_left:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        fig.patch.set_facecolor("#111827")
                        ax.set_facecolor("#111827")
                        colors = ["#3b82f6" if value == 0 else "#ef4444" if value == 1 else "#9ca3af" for value in class_counts.index]
                        wedges, _, _ = ax.pie(
                            class_counts.values,
                            labels=None,
                            autopct=lambda pct: f"{pct:.2f}%" if pct >= 0.5 else "",
                            startangle=90,
                            colors=colors,
                            textprops={"color": "#f3f4f6"},
                            wedgeprops={"width": 0.42, "edgecolor": "#111827"},
                        )
                        ax.set_title("Class Share", color="#f3f4f6", loc="left", pad=12)
                        ax.legend(wedges, class_labels, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, labelcolor="#e5e7eb")
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    with class_right:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        fig.patch.set_facecolor("#111827")
                        ax.set_facecolor("#111827")
                        bars = ax.bar(class_labels, class_counts.values, color=colors, width=0.55)
                        ax.set_title("Transaction Count by Class", color="#f3f4f6", loc="left", pad=12)
                        ax.set_ylabel("Transactions", color="#cbd5e1")
                        ax.tick_params(colors="#cbd5e1", axis="x")
                        ax.tick_params(colors="#cbd5e1", axis="y")
                        ax.grid(axis="y", color="#374151", linestyle="--", alpha=0.6)
                        ax.set_axisbelow(True)
                        for spine in ax.spines.values():
                            spine.set_visible(False)
                        ax.bar_label(bars, labels=[f"{int(v):,}" for v in class_counts.values], padding=3, color="#e5e7eb")
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    if 1 in class_counts.index:
                        fraud_share = class_counts.loc[1] / len(analysis_df) * 100
                        st.caption(f"Fraud prevalence in this file: {fraud_share:.3f}%")

                numeric_df = analysis_df.select_dtypes(include=np.number)
                if not numeric_df.empty:
                    st.subheader("Numeric Feature Summary")
                    with st.expander("View descriptive statistics table"):
                        st.dataframe(
                            numeric_df.describe().T.rename_axis("Feature").reset_index(),
                            use_container_width=True,
                            hide_index=True,
                        )

                    # Amount distribution: histogram plus a log-scaled view when values are highly skewed.
                    if "Amount" in numeric_df.columns:
                        st.subheader("Transaction Amount Distribution")
                        amount = numeric_df["Amount"].dropna()
                        if not amount.empty:
                            amount_cols = st.columns(4)
                            amount_cols[0].metric("Mean", f"{amount.mean():,.2f}")
                            amount_cols[1].metric("Median", f"{amount.median():,.2f}")
                            amount_cols[2].metric("Minimum", f"{amount.min():,.2f}")
                            amount_cols[3].metric("Maximum", f"{amount.max():,.2f}")
                            fig, ax = plt.subplots(figsize=(10, 4))
                            fig.patch.set_facecolor("#111827")
                            ax.set_facecolor("#111827")
                            ax.hist(amount, bins=50, color="#22d3ee", edgecolor="#111827")
                            ax.set_title("Transaction Amount Frequency", color="#f3f4f6", loc="left", pad=12)
                            ax.set_xlabel("Amount", color="#cbd5e1")
                            ax.set_ylabel("Number of Transactions", color="#cbd5e1")
                            ax.tick_params(colors="#cbd5e1")
                            ax.grid(axis="y", color="#374151", linestyle="--", alpha=0.6)
                            ax.set_axisbelow(True)
                            for spine in ax.spines.values():
                                spine.set_visible(False)
                            fig.tight_layout()
                            st.pyplot(fig, use_container_width=True)
                            plt.close(fig)

                    if "Time" in numeric_df.columns:
                        time_values = numeric_df["Time"].dropna()
                        if not time_values.empty:
                            st.subheader("Transaction Activity Over Time")
                            fig, ax = plt.subplots(figsize=(10, 3.8))
                            fig.patch.set_facecolor("#111827")
                            ax.set_facecolor("#111827")
                            ax.hist(time_values, bins=40, color="#8b5cf6", edgecolor="#111827")
                            ax.set_title("Transaction Count by Time Interval", color="#f3f4f6", loc="left", pad=12)
                            ax.set_xlabel("Time (seconds from dataset start)", color="#cbd5e1")
                            ax.set_ylabel("Transactions", color="#cbd5e1")
                            ax.tick_params(colors="#cbd5e1")
                            ax.grid(axis="y", color="#374151", linestyle="--", alpha=0.6)
                            ax.set_axisbelow(True)
                            for spine in ax.spines.values():
                                spine.set_visible(False)
                            fig.tight_layout()
                            st.pyplot(fig, use_container_width=True)
                            plt.close(fig)

                st.subheader("Data Preview")
                st.dataframe(analysis_df.head(100), use_container_width=True, hide_index=True)
                st.caption("Preview is limited to the first 100 rows for readability.")
        except Exception as exc:
            st.error(f"Could not analyze the uploaded CSV: {exc}")

# --------------------------------------------------
# Batch transaction scoring
# --------------------------------------------------
with tab_batch:
    st.header("Batch Transaction Risk Assessment")
    st.write("Upload a CSV containing all required model features. Extra columns, including `Class`, are retained in the output but not used for scoring.")

    uploaded_file = st.file_uploader("Choose a transaction CSV file", type=["csv"], key="batch_csv")
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            missing_features = [col for col in feature_columns if col not in input_df.columns]
            if missing_features:
                st.error("The uploaded file is missing required features: " + ", ".join(missing_features))
            elif input_df.empty:
                st.warning("The uploaded CSV contains no rows.")
            else:
                results_df = score_transactions(input_df)
                total_transactions = len(results_df)
                flagged_transactions = int(results_df["Predicted_Fraud"].sum())
                risk_counts = results_df["Risk_Level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
                low_risk = int(risk_counts["Low"])
                medium_risk = int(risk_counts["Medium"])
                high_risk = int(risk_counts["High"])

                st.subheader("Prediction Summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Transactions Scored", f"{total_transactions:,}")
                m2.metric("Flagged as Fraud", f"{flagged_transactions:,}")
                m3.metric("Medium Risk", f"{medium_risk:,}")
                m4.metric("High Risk", f"{high_risk:,}")

                st.subheader("Risk Distribution")
                chart_bg = "#111827"
                text_color = "#e5e7eb"
                grid_color = "#334155"
                risk_order = ["Low", "Medium", "High"]
                risk_colors = ["#3b82f6", "#f59e0b", "#ef4444"]
                fig, ax = plt.subplots(figsize=(9, 4))
                fig.patch.set_facecolor(chart_bg)
                ax.set_facecolor(chart_bg)
                bars = ax.bar(risk_order, risk_counts.reindex(risk_order).values, color=risk_colors, width=0.58, edgecolor="none")
                ax.set_title("Transaction Risk Distribution", color=text_color, fontsize=14, fontweight="bold", loc="left", pad=16)
                ax.set_xlabel("Risk Level", color=text_color, labelpad=10)
                ax.set_ylabel("Number of Transactions", color=text_color)
                ax.tick_params(axis="x", colors=text_color)
                ax.tick_params(axis="y", colors="#94a3b8")
                ax.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.7, alpha=0.7)
                ax.set_axisbelow(True)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                max_count = int(risk_counts.max())
                ax.set_ylim(0, max_count * 1.15 if max_count > 0 else 1)
                ax.bar_label(bars, labels=[f"{v:,}" for v in risk_counts.reindex(risk_order).values], padding=5, color=text_color, fontsize=10, fontweight="bold")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.dataframe(risk_counts.rename("Transactions").rename_axis("Risk Level").reset_index(), hide_index=True, use_container_width=True)

                st.subheader("Transactions for Review")
                review_df = results_df[results_df["Predicted_Fraud"] == 1].copy()
                if review_df.empty:
                    st.info("No transactions were flagged for review.")
                else:
                    review_df = review_df.sort_values("Fraud_Probability", ascending=False)
                    review_columns = [c for c in ["Time", "Amount", "Fraud_Probability", "Risk_Level", "Predicted_Fraud"] if c in review_df.columns]
                    st.dataframe(review_df[review_columns], use_container_width=True)

                st.subheader("Scored Transactions")
                st.dataframe(results_df, use_container_width=True)
                csv_output = results_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Scored Transactions", data=csv_output, file_name="fraud_risk_predictions.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not process the uploaded file: {exc}")

# --------------------------------------------------
# Single transaction assessment and one-click demo
# --------------------------------------------------
with tab_single:
    st.header("Single Transaction Risk Assessment")
    st.write("Enter transaction details and the anonymized V-features. For a meaningful assessment, use values prepared in the same way as the model's training data.")

    with st.form("single_transaction_form"):
        st.subheader("Transaction details")
        c1, c2 = st.columns(2)
        with c1:
            transaction_time = st.number_input("Time (seconds from dataset start)", min_value=0.0, value=0.0, step=1.0)
        with c2:
            transaction_amount = st.number_input("Amount", min_value=0.0, value=0.0, step=1.0)

        with st.expander("Advanced: V1–V28 features", expanded=False):
            st.caption("These anonymized features are required by the model. Enter values from the transaction record.")
            v_values = {}
            for start in range(1, 29, 4):
                feature_group = st.columns(4)
                for offset, column in enumerate(feature_group):
                    feature_num = start + offset
                    if feature_num <= 28:
                        feature_name = f"V{feature_num}"
                        with column:
                            v_values[feature_name] = st.number_input(feature_name, value=0.0, format="%.6f", key=f"single_{feature_name}")
        submitted = st.form_submit_button("Assess Transaction Risk")

    if submitted:
        transaction_data = {"Time": transaction_time, **v_values, "Amount": transaction_amount}
        transaction_df = pd.DataFrame([[transaction_data[col] for col in feature_columns]], columns=feature_columns)
        fraud_probability = float(model.predict_proba(transaction_df)[0, 1])
        fraud_prediction = int(fraud_probability >= threshold)
        risk_level = risk_level_for(fraud_probability)

        st.subheader("Assessment Result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Fraud Probability", f"{fraud_probability:.2%}")
        r2.metric("Risk Level", risk_level)
        r3.metric("Fraud Alert", "Yes" if fraud_prediction else "No")
        if fraud_prediction:
            st.error("This transaction is above the configured fraud threshold and should be reviewed.")
        else:
            st.success("This transaction is below the configured fraud threshold.")
        st.caption("This is a model-based risk assessment, not a definitive fraud determination.")

    st.divider()
    st.header("One-Click Sample Demo")
    st.write("Load a known fraud transaction from the saved test dataset and run it through the model.")
    if st.button("Run Sample Fraud Transaction"):
        test_path = PROCESSED_DIR / "test.csv"
        if not test_path.exists():
            st.error(f"Test dataset not found: {test_path}")
        else:
            try:
                sample_df = pd.read_csv(test_path)
                if "Class" not in sample_df.columns:
                    st.error("The test dataset must contain the Class column to select a known fraud example.")
                else:
                    fraud_rows = sample_df[sample_df["Class"] == 1]
                    if fraud_rows.empty:
                        st.error("No fraud examples were found in the test dataset.")
                    else:
                        sample = fraud_rows.iloc[0]
                        sample_input = sample[feature_columns].to_frame().T
                        sample_probability = float(model.predict_proba(sample_input)[0, 1])
                        sample_prediction = int(sample_probability >= threshold)
                        sample_risk = risk_level_for(sample_probability)
                        st.subheader("Sample Transaction Result")
                        d1, d2, d3 = st.columns(3)
                        d1.metric("Predicted Fraud Probability", f"{sample_probability:.2%}")
                        d2.metric("Risk Level", sample_risk)
                        d3.metric("Fraud Alert", "Yes" if sample_prediction else "No")
                        st.caption(f"Actual test-set label: {int(sample['Class'])} (1 = fraud, 0 = legitimate)")
                        with st.expander("View sample transaction features"):
                            st.dataframe(sample[feature_columns].to_frame().T, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not run the sample demo: {exc}")

# --------------------------------------------------
# Model details
# --------------------------------------------------
with tab_details:
    st.header("Model Details")
    st.write("Technical configuration and interpretation of the risk scores used by the assessment tools.")

    st.markdown(f"**Model:** {config.get('model_name', 'Random Forest')} classifier")
    st.markdown(f"**Configured fraud alert threshold:** `{threshold:.2f}` ({threshold:.0%})")
    st.markdown(f"**Required input features ({len(feature_columns)}):**")
    st.code(", ".join(feature_columns), language="text")

    st.markdown("**Risk bands**")
    st.markdown(
        f"- **Low:** predicted fraud probability below 5%\n"
        f"- **Medium:** 5% to below {threshold:.0%}\n"
        f"- **High:** at or above {threshold:.0%}"
    )
    st.info("These are model-based risk estimates for decision support. Review flagged transactions; the output is not a definitive or standalone fraud determination.")

st.divider()
st.caption("Risk levels are based on predicted fraud probability. This tool supports risk assessment and should not be treated as a standalone decision system.")
