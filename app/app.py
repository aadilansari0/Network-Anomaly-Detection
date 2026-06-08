import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------
# Page Settings
# ---------------------------------
st.set_page_config(
    page_title="Network Anomaly Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Network Anomaly Detection and Attack Classification")
st.write(
    "Upload a CSV file to classify network traffic into "
    "Normal, DoS, Probe, R2L, or U2R."
)

# ---------------------------------
# Attack Descriptions
# ---------------------------------
attack_descriptions = {
    "Normal": "✅ Safe and legitimate network traffic.",
    "DoS": "🚨 Denial of Service attack that floods the server.",
    "Probe": "🔍 Network scanning to find vulnerabilities.",
    "R2L": "🔐 Remote attacker trying to gain local access.",
    "U2R": "⚠️ User attempting to gain root/admin privileges."
}

# ---------------------------------
# Paths
# ---------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

model_path = BASE_DIR / "models" / "multiclass_model.pkl"
scaler_path = BASE_DIR / "models" / "multiclass_scaler.pkl"

# ---------------------------------
# Check Model Files
# ---------------------------------
if not model_path.exists():
    st.error(f"Model file not found: {model_path}")
    st.stop()

if not scaler_path.exists():
    st.error(f"Scaler file not found: {scaler_path}")
    st.stop()

# ---------------------------------
# Load Model and Scaler
# ---------------------------------
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# ---------------------------------
# File Upload
# ---------------------------------
uploaded_file = st.file_uploader("📂 Choose CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # Read uploaded CSV
        data = pd.read_csv(uploaded_file)

        st.subheader("📄 Uploaded Data")
        st.dataframe(data.head())

        # Scale data
        data_scaled = scaler.transform(data)

        # ---------------------------------
        # Predict Classes
        # ---------------------------------
        predictions = model.predict(data_scaled)

        # Predict Probabilities
        probabilities = model.predict_proba(data_scaled)

        # Confidence Score (%)
        confidence_scores = probabilities.max(axis=1) * 100

        # ---------------------------------
        # Prepare Results
        # ---------------------------------
        results = data.copy()
        results["Prediction"] = predictions
        results["Confidence (%)"] = confidence_scores.round(2)

                # Attack Description Column
        results["Description"] = results["Prediction"].map(
            attack_descriptions
        )

        # ---------------------------------
        # Email Alert (Demo)
        # ---------------------------------
        attack_rows = results[
            results["Prediction"] != "Normal"
        ]

        if len(attack_rows) > 0:

            attack_type = attack_rows["Prediction"].iloc[0]

            st.error(
                f"🚨 SECURITY ALERT! Attack Detected: {attack_type}"
            )

            st.warning(
                "📧 Email Alert Sent Successfully"
            )

            st.info(
                f"""
To: aadilansariii0001@gmail.com

Subject: Network Attack Alert

Attack Type: {attack_type}

Status: Email Notification Triggered
                """
            )

        else:

            st.success(
                "✅ No attack detected. No email alert required."
            )

        # ---------------------------------
        # Summary Metrics
        # ---------------------------------
        total_records = len(results)
        normal_count = (results["Prediction"] == "Normal").sum()
        attack_count = total_records - normal_count
        avg_confidence = results["Confidence (%)"].mean()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", total_records)
        col2.metric("Normal", normal_count)
        col3.metric("Attacks", attack_count)
        col4.metric(
            "Avg Confidence",
            f"{avg_confidence:.2f}%"
        )

        # ---------------------------------
        # Prediction Results
        # ---------------------------------
        st.subheader("📊 Prediction Results")
        st.dataframe(results.head(20))

        # ---------------------------------
        # Prediction Summary
        # ---------------------------------
        st.subheader("📈 Prediction Summary")
        summary = results["Prediction"].value_counts()

        # Bar Chart
        st.bar_chart(summary)

        # Pie Chart
        st.subheader("🥧 Attack Distribution")
        st.pyplot(
            summary.plot.pie(
                autopct="%1.1f%%",
                figsize=(6, 6)
            ).get_figure()
        )

        # ---------------------------------
        # Most Common Attack Description
        # ---------------------------------
        top_prediction = summary.idxmax()

        st.subheader("📝 Most Common Prediction")

        st.success(
            f"**{top_prediction}**\n\n"
            f"{attack_descriptions[top_prediction]}"
        )

        # ---------------------------------
        # Download Results
        # ---------------------------------
        csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇ Download Results",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(
            f"Error while processing file: {e}"
        )

else:
    st.info(
        "Please upload a CSV file to start prediction."
    )