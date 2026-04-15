from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── Paths & constants ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart_csv.csv"

FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

TEXT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


# ── Train model (cached so it only runs once) ─────────────────────
@st.cache_resource
def train_model():
    if not DATA_PATH.exists():
        return None, None, None

    df = pd.read_csv(DATA_PATH)
    df.drop(columns=["id", "dataset"], inplace=True, errors="ignore")
    df.rename(columns={"thalch": "thalach"}, inplace=True)

    # Fill numeric missing values
    for col in ["trestbps", "chol", "thalach", "oldpeak", "ca"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    # Fill categorical missing values
    for col in ["slope", "thal", "fbs", "exang", "restecg", "sex", "cp"]:
        if col in df.columns:
            s = df[col].astype("string")
            m = s.mode(dropna=True)
            fill = m.iloc[0] if not m.empty else ""
            df[col] = s.fillna(fill)

    # Encode text columns
    encoders: dict[str, LabelEncoder] = {}
    for col in TEXT_COLS:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Binary target
    df["num"] = df["num"].apply(lambda x: 1 if x > 0 else 0)

    X = df.drop(columns=["num"])
    y = df["num"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=3000)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    return model, encoders, float(acc)


def encode_value(encoders, name, value):
    le = encoders[name]
    try:
        return int(le.transform([value])[0])
    except Exception:
        return int(le.transform([le.classes_[0]])[0])


# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
)

# ── Custom CSS for a polished look ────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        text-align: center;
    }

    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }

    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.85;
        font-size: 1rem;
    }

    .accuracy-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        padding: 0.4rem 1rem;
        border-radius: 20px;
        margin-top: 1rem;
        font-weight: 600;
        font-size: 0.95rem;
    }

    .result-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        text-align: center;
    }

    .result-healthy {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border: 1px solid #28a745;
        color: #155724;
    }

    .result-danger {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border: 1px solid #dc3545;
        color: #721c24;
    }

    .result-card h2 {
        margin: 0 0 0.5rem 0;
        font-size: 1.5rem;
    }

    .result-card p {
        margin: 0.25rem 0;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Train model ───────────────────────────────────────────────────
model, encoders, accuracy = train_model()

# ── Header ────────────────────────────────────────────────────────
acc_html = ""
if accuracy is not None:
    acc_html = f'<div class="accuracy-badge">Model Accuracy: {accuracy * 100:.1f}%</div>'

st.markdown(f"""
<div class="main-header">
    <h1>❤️ Heart Disease Prediction</h1>
    <p>Enter patient details to estimate risk using a logistic regression model.</p>
    {acc_html}
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error(f"⚠️ Missing data file: **{DATA_PATH.name}**. Place it next to `streamlit_app.py`.")
    st.stop()

# ── Input form ────────────────────────────────────────────────────
st.subheader("📋 Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=list(encoders["sex"].classes_))
    cp = st.selectbox("Chest Pain Type", options=list(encoders["cp"].classes_))
    trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=250, value=120)

with col2:
    chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120?", options=list(encoders["fbs"].classes_))
    restecg = st.selectbox("Resting ECG", options=list(encoders["restecg"].classes_))
    thalach = st.number_input("Max Heart Rate", min_value=60, max_value=220, value=150)

with col3:
    exang = st.selectbox("Exercise Induced Angina?", options=list(encoders["exang"].classes_))
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope", options=list(encoders["slope"].classes_))
    ca = st.number_input("Major Vessels (0-3)", min_value=0, max_value=3, value=0)

thal = st.selectbox("Thalassemia", options=list(encoders["thal"].classes_))

st.markdown("---")

# ── Predict button ────────────────────────────────────────────────
col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
with col_btn2:
    predict_clicked = st.button("🔍 Predict Risk", use_container_width=True, type="primary")

if predict_clicked:
    input_data = {
        "age": age,
        "sex": encode_value(encoders, "sex", str(sex)),
        "cp": encode_value(encoders, "cp", str(cp)),
        "trestbps": trestbps,
        "chol": chol,
        "fbs": encode_value(encoders, "fbs", str(fbs)),
        "restecg": encode_value(encoders, "restecg", str(restecg)),
        "thalach": thalach,
        "exang": encode_value(encoders, "exang", str(exang)),
        "oldpeak": oldpeak,
        "slope": encode_value(encoders, "slope", str(slope)),
        "ca": ca,
        "thal": encode_value(encoders, "thal", str(thal)),
    }

    input_df = pd.DataFrame([input_data], columns=FEATURE_ORDER)
    prediction = int(model.predict(input_df)[0])
    prob = model.predict_proba(input_df)[0]

    if prediction == 1:
        st.markdown(f"""
        <div class="result-card result-danger">
            <h2>⚠️ High Risk of Heart Disease</h2>
            <p><strong>Confidence: {prob[1] * 100:.1f}%</strong></p>
            <p>Please consult a cardiologist as soon as possible.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card result-healthy">
            <h2>✅ Healthy Heart</h2>
            <p><strong>Confidence: {prob[0] * 100:.1f}%</strong></p>
            <p>Keep up the healthy lifestyle and regular checkups.</p>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.caption("⚕️ This tool is for educational use only and is not medical advice.")
