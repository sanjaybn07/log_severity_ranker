import streamlit as st
import joblib
import numpy as np

# Load trained model and vectorizer
model = joblib.load("severity_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Severity colors for UI
SEVERITY_COLORS = {
    "ERROR": "🔴 **ERROR**",
    "WARN": "🟡 **WARN**",
    "INFO": "🟢 **INFO**",
    "DEBUG": "🔵 **DEBUG**",
    "FATAL": "⚫ **FATAL (CRITICAL)**"
}

def predict_severity(log_message):
    vec = vectorizer.transform([log_message])
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    confidence = np.max(probs) * 100
    return pred, confidence

# Streamlit UI
st.set_page_config(page_title="Log Severity Ranker", page_icon="📝")

st.title("📝 Log Severity Ranker")
st.write("Enter any log message below and the AI model will classify it into a severity level.")

log_text = st.text_area("Enter log message:", height=150)

if st.button("Predict Severity"):
    if log_text.strip() == "":
        st.warning("Please enter a log message.")
    else:
        severity, confidence = predict_severity(log_text.upper())

        # Color-coded result
        st.markdown(f"### Predicted Severity: {SEVERITY_COLORS[severity]}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        st.success("Prediction completed successfully!")
