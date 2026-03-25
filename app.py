import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

df_sample = X_test.copy()
df_sample.to_csv("real_input.csv", index=False)

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="AI Fraud Detection", layout="wide")

# ---------------- LOAD MODELS ---------------- #
scaler = joblib.load("fraud_detection_models/scaler.pkl")
rf     = joblib.load("fraud_detection_models/random_forest.pkl")
xgb    = joblib.load("fraud_detection_models/xgboost.pkl")
lstm   = load_model("fraud_detection_models/lstm_model.keras")

with open("fraud_detection_models/metadata.json") as f:
    meta = json.load(f)

FEATURE_COLS = meta["feature_columns"]
THRESHOLD    = meta["optimal_threshold"]

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("⚙️ Options")
mode = st.sidebar.radio("Select Mode", ["Single Prediction", "Bulk Prediction"])

st.title("💳 AI Fraud Detection Dashboard")

# ================= SINGLE PREDICTION ================= #
if mode == "Single Prediction":

    st.subheader("🔍 Enter Transaction Details")

    cols = st.columns(3)
    input_data = {}

    for i, col in enumerate(FEATURE_COLS):
        input_data[col] = cols[i % 3].number_input(col, value=0.0)

    if st.button("Check Fraud"):

        df = pd.DataFrame([input_data])
        X = scaler.transform(df)

        p_xgb  = xgb.predict_proba(X)[0][1]
        p_rf   = rf.predict_proba(X)[0][1]
        p_lstm = lstm.predict(X.reshape(1,1,-1))[0][0]

        score = (0.35*p_lstm)+(0.35*p_xgb)+(0.20*p_rf)

        st.subheader("📊 Prediction Result")

        if score >= THRESHOLD:
            st.error(f"🚨 FRAUD DETECTED | Score: {score:.4f}")
        else:
            st.success(f"✅ LEGITIMATE | Score: {score:.4f}")

        # -------- Chart -------- #
        fig, ax = plt.subplots()
        ax.bar(["Fraud Probability"], [score])
        ax.set_ylim(0,1)
        st.pyplot(fig)

        # -------- Model Breakdown -------- #
        st.subheader("🧠 Model Contributions")
        st.write({
            "XGBoost": round(p_xgb,4),
            "Random Forest": round(p_rf,4),
            "LSTM": round(p_lstm,4)
        })

        # -------- Risk Level -------- #
        if score >= 0.8:
            st.error("🔴 HIGH RISK")
        elif score >= 0.5:
            st.warning("🟡 MEDIUM RISK")
        elif score >= 0.2:
            st.info("🟢 LOW RISK")
        else:
            st.success("✅ VERY LOW RISK")

# ================= BULK PREDICTION ================= #
elif mode == "Bulk Prediction":

    st.subheader("📁 Upload CSV File")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)

        st.write("Preview:", df.head())

        try:
            X = scaler.transform(df[FEATURE_COLS])

            p_xgb  = xgb.predict_proba(X)[:,1]
            p_rf   = rf.predict_proba(X)[:,1]
            p_lstm = lstm.predict(X.reshape(X.shape[0],1,X.shape[1])).flatten()

            scores = (0.35*p_lstm)+(0.35*p_xgb)+(0.20*p_rf)

            df["Fraud_Score"] = scores
            df["Prediction"] = np.where(scores >= THRESHOLD, "Fraud", "Legit")

            st.success("✅ Prediction Completed")

            st.dataframe(df)

            # Download button
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Results", csv, "results.csv", "text/csv")

        except Exception as e:
            st.error(f"Error: {e}")