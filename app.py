import streamlit as st
import pandas as pd
import joblib

# Load Model and Encoders
model = joblib.load("models/model.pkl")
encoders = joblib.load("models/encoders.pkl")
target_encoder = joblib.load("models/target_encoder.pkl")

# Page Setup
st.set_page_config(
    page_title="ThreatShield AI",
    page_icon="🛡️",
    layout="wide"
)

# Header
st.title("🛡️ ThreatShield AI")

st.caption(
    "Machine Learning Powered Intrusion Detection & Threat Intelligence Platform"
)

st.markdown("""
### AI-Powered Intrusion Detection & Threat Intelligence Dashboard

Upload network traffic data and detect potential cyber threats using Machine Learning.
""")

st.divider()

# Upload CSV
uploaded_file = st.file_uploader(
    "📂 Upload CSV File",
    type=["csv"]
)

if uploaded_file:

    try:

        df = pd.read_csv(uploaded_file)

        # Remove target column if present
        if "class" in df.columns:
            df = df.drop("class", axis=1)

        original_df = df.copy()

        # Encode categorical columns
        for column in encoders:

            if column in df.columns:

                df[column] = encoders[column].transform(df[column])

        # Predictions
        predictions = model.predict(df)

        confidence = model.predict_proba(df).max(axis=1) * 100

        predicted_labels = target_encoder.inverse_transform(predictions)

        original_df["Prediction"] = predicted_labels

        # Risk Level
        risk_level = []

        for label in predicted_labels:

            if label.lower() == "anomaly":
                risk_level.append("🔴 High Risk")
            else:
                risk_level.append("🟢 Safe")

        original_df["Risk Level"] = risk_level

        # Show Results
        st.subheader("🛡️ Detection Results")

        st.dataframe(original_df)

        # Metrics
        threat_count = (
            original_df["Risk Level"] == "🔴 High Risk"
        ).sum()

        safe_count = (
            original_df["Risk Level"] == "🟢 Safe"
        ).sum()

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Threats Detected",
                threat_count
            )

        with col2:
            st.metric(
                "Safe Traffic",
                safe_count
            )


        # Recommendation
        st.subheader("🔐 Security Assessment")

        if threat_count > 0:

            st.error(f"""
            {threat_count} suspicious records detected.

            Recommended Actions:
            • Review network logs
            • Monitor incoming traffic
            • Enable firewall protection
            • Block suspicious IP addresses
            • Investigate anomalous activity
            """)

        else:

            st.success("""
            No significant threats detected.

            Network traffic appears safe.
            """)

    except Exception as e:

        st.exception(e)

else:

    st.info("Upload a CSV file to begin analysis.")