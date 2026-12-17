from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_loader import ROOT, DATA_DIR, load_uci_dataset
from src.train import train
from src.genai_helper import generate_quality_explanation

st.set_page_config(page_title="QualityMind AI", page_icon="🏭", layout="wide")
st.title("🏭 QualityMind AI")
st.caption("AI-assisted manufacturing quality analytics | UCI Steel Plates Faults")

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DATA_DIR.mkdir(exist_ok=True)

def ensure_assets():
    data_path = DATA_DIR / "steel_faults.csv"
    if not data_path.exists():
        with st.spinner("Downloading the public UCI dataset..."):
            load_uci_dataset()
    if not (MODEL_DIR / "fault_classifier.joblib").exists():
        with st.spinner("Training machine-learning models..."):
            train()

try:
    ensure_assets()
    df = pd.read_csv(DATA_DIR / "steel_faults.csv")
    df = df.rename(columns={"h": "X_Minimum"})
    classifier = joblib.load(MODEL_DIR / "fault_classifier.joblib")
    anomaly_model = joblib.load(MODEL_DIR / "anomaly_detector.joblib")
    metrics = json.loads((REPORT_DIR / "metrics.json").read_text())
except Exception as exc:
    st.error(f"Setup failed: {exc}")
    st.info("Check your internet connection and install packages from requirements.txt, then run the setup commands in README.md.")
    st.stop()

target = "Fault_Type"
feature_names = metrics["feature_names"]
X = df[feature_names].apply(pd.to_numeric, errors="coerce")
fault_counts = df[target].value_counts().rename_axis("Fault_Type").reset_index(name="Count")
anomaly_flags = (anomaly_model.predict(X) == -1)
anomaly_count = int(anomaly_flags.sum())

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", "🔮 Predict a defect", "🚨 Anomaly detection", "✨ GenAI quality assistant"
])

with tab1:
    st.subheader("Manufacturing quality overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Inspected records", f"{len(df):,}")
    c2.metric("Fault categories", str(df[target].nunique()))
    c3.metric("Anomaly flags", f"{anomaly_count:,}")
    c4.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.bar(fault_counts, x="Fault_Type", y="Count",
                               title="Recorded defects by category",
                               color="Fault_Type"), use_container_width=True)
    with right:
        st.plotly_chart(px.pie(fault_counts, names="Fault_Type", values="Count",
                               title="Share of recorded defect categories"),
                        use_container_width=True)
    st.subheader("Dataset preview")
    st.dataframe(df.head(15), use_container_width=True)
    st.download_button("Download Power BI dataset",
                       (DATA_DIR / "powerbi_quality_data.csv").read_bytes(),
                       file_name="powerbi_quality_data.csv",
                       mime="text/csv")

with tab2:
    st.subheader("Predict a steel plate fault")
    st.write("Enter feature values. Defaults are set to the dataset median; change them to test scenarios.")
    defaults = X.median(numeric_only=True)
    with st.form("prediction_form"):
        cols = st.columns(3)
        values = {}
        for i, feature in enumerate(feature_names):
            with cols[i % 3]:
                values[feature] = st.number_input(
                    feature, value=float(defaults[feature]),
                    format="%.4f", key=f"input_{feature}"
                )
        submitted = st.form_submit_button("Predict fault")
    if submitted:
        row = pd.DataFrame([values], columns=feature_names)
        pred = classifier.predict(row)[0]
        probabilities = classifier.predict_proba(row)[0]
        confidence = float(probabilities.max())
        st.success(f"Predicted category: **{pred}**")
        st.metric("Model confidence (highest class probability)", f"{confidence:.1%}")
        prob_df = pd.DataFrame({"Fault": classifier.classes_, "Probability": probabilities})
        st.plotly_chart(px.bar(prob_df, x="Fault", y="Probability",
                               title="Model class probabilities"),
                        use_container_width=True)
        st.caption("This is a model estimate, not a confirmed inspection result.")

with tab3:
    st.subheader("Unusual-record detection")
    st.write("Isolation Forest flags records that differ from the learned feature patterns.")
    anomaly_df = df.copy()
    anomaly_df["Anomaly"] = pd.Series(anomaly_flags, index=df.index).map({True: "Flagged", False: "Typical"})
    st.metric("Records flagged for review", f"{anomaly_count:,}", 
              f"{anomaly_count / len(df):.1%} of dataset")
    st.dataframe(anomaly_df[anomaly_df["Anomaly"] == "Flagged"].head(100),
                 use_container_width=True)
    st.download_button("Download anomaly review file",
                       anomaly_df.to_csv(index=False),
                       file_name="anomaly_review.csv", mime="text/csv")
    st.warning("An anomaly is not automatically a defect. It is a record worth reviewing.")

with tab4:
    st.subheader("AI-generated quality explanation")
    st.write("The assistant receives aggregate statistics and model metrics, not the full raw dataset.")
    summary = {
        "records": int(len(df)),
        "top_fault": str(fault_counts.iloc[0]["Fault_Type"]),
        "top_fault_count": int(fault_counts.iloc[0]["Count"]),
        "fault_counts": dict(zip(fault_counts["Fault_Type"], fault_counts["Count"].astype(int))),
        "anomaly_count": anomaly_count,
        "anomaly_rate": anomaly_count / len(df),
        "test_accuracy": metrics["accuracy"],
        "weighted_f1": metrics["weighted_f1"]
    }
    st.json(summary)
    if st.button("Generate quality report"):
        with st.spinner("Preparing evidence-based explanation..."):
            try:
                report = generate_quality_explanation(summary)
                st.markdown(report)
                st.download_button("Download report", report,
                                   file_name="quality_report.txt", mime="text/plain")
            except Exception as exc:
                st.error(f"GenAI request failed: {exc}")
                st.info("Check your API key and model setting in .env. The rest of the app works without GenAI.")

st.sidebar.header("About this project")
st.sidebar.write("A portfolio prototype for defect analytics, classification, anomaly detection and AI-assisted reporting.")
st.sidebar.caption("Historical public dataset; not a production inspection system.")
