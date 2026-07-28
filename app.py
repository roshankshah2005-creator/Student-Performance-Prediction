import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Performance Predictor", 
    page_icon="🎓", 
    layout="centered"
)

# --------------------------------------------------
# CUSTOM CSS (Premium Glassmorphism & Animations)
# --------------------------------------------------

st.markdown(
    """
<style>
/* Import a modern geometric font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Animated Premium Background */
.stApp {
    background: linear-gradient(-45deg, #f3e7e9, #e3eeff, #e0c3fc, #8ec5fc);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}

@keyframes gradientBG {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Force standard text and alert text to be dark and readable */
.stMarkdown p, .stMarkdown li {
    color: #1e293b !important;
    font-size: 1.05rem;
    font-weight: 500;
}

[data-testid="stAlert"] * {
    color: #1e293b !important;
    font-weight: 600 !important;
}

/* Title Text - Vibrant Indigo to Pink Gradient */
.title-text {
    background: linear-gradient(135deg, #4338ca, #ec4899, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 56px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 10px;
    padding-bottom: 5px;
}

/* Subtitle */
.subtitle-text {
    text-align: center;
    color: #4b5563;
    font-size: 1.15rem;
    font-weight: 600;
    margin-bottom: 40px;
    letter-spacing: 0.5px;
}

/* Subheaders (📚 Study & 🏫 Academic) */
h3 {
    color: #4338ca !important; 
    font-weight: 700 !important;
}

/* Input Labels (Hours Studied, Sleep Hours, etc.) */
[data-testid="stWidgetLabel"] p {
    color: #1e293b !important; 
    font-size: 1.05rem !important;
    font-weight: 600 !important;
}

/* Input Containers - Glassmorphism Effect */
[data-testid="stNumberInput"] {
    background: rgba(255, 255, 255, 0.65);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    padding: 12px 16px;
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.8);
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.04);
    transition: all 0.3s ease;
}

[data-testid="stNumberInput"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
    background: rgba(255, 255, 255, 0.9);
}

/* Prediction Button - Animated Glow */
div.stButton > button:first-child {
    width: 100%;
    height: 65px;
    border: none;
    border-radius: 16px;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
    background-size: 200% auto;
    color: white !important;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 1px;
    transition: 0.5s;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    margin-top: 15px;
}

div.stButton > button:hover {
    background-position: right center;
    transform: translateY(-3px);
    box-shadow: 0 10px 25px rgba(236, 72, 153, 0.5);
}

/* Result Card - Floating Glassmorphism */
.result-card {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 1);
    padding: 40px;
    border-radius: 24px;
    box-shadow: 0 15px 35px rgba(0, 0, 0, 0.1);
    text-align: center;
    margin-top: 30px;
    animation: slideUp 0.6s ease-out;
}

@keyframes slideUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Result Card Title ("Predicted Exam Score") */
.result-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 10px;
}

/* Score Typography - Emerald to Sky Blue Gradient */
.score {
    font-size: 85px;
    font-weight: 800;
    background: linear-gradient(135deg, #10b981, #0ea5e9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
    line-height: 1.1;
    filter: drop-shadow(0px 8px 12px rgba(16, 185, 129, 0.25));
}

/* "out of 100" text */
.small {
    font-size: 18px;
    color: #0284c7;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 5px;
}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# MODEL & DATA PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Check both root directory and 'data/' subfolder for CSV
PRIMARY_DATA_PATH = os.path.join(BASE_DIR, "data", "StudentPerformanceFactors.csv")
FALLBACK_DATA_PATH = os.path.join(BASE_DIR, "StudentPerformanceFactors.csv")

if os.path.exists(PRIMARY_DATA_PATH):
    DATA_PATH = PRIMARY_DATA_PATH
else:
    DATA_PATH = FALLBACK_DATA_PATH

MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "student_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------------------------
# MODEL LOADER
# --------------------------------------------------

@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass

    if not os.path.exists(DATA_PATH):
        st.error("❌ Dataset not found!")
        st.info(
            f"Please place `StudentPerformanceFactors.csv` inside `{BASE_DIR}` or `{os.path.join(BASE_DIR, 'data')}`"
        )
        return None

    df = pd.read_csv(DATA_PATH)

    X = df[["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores"]]
    y = df["Exam_Score"]

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

    return model

model = load_or_train_model()

if model is None:
    st.stop()

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="title-text">🎓 Student Performance Predictor</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle-text">Predict the expected exam score using important academic factors.</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------
# INPUTS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.subheader("📚 Study")
    hours = st.number_input("Hours Studied", 0, 50, 20)
    sleep = st.number_input("Sleep Hours", 0, 12, 7)

with col2:
    st.subheader("🏫 Academic")
    attendance = st.number_input("Attendance (%)", 0, 100, 80)
    previous = st.number_input("Previous Score", 0, 100, 75)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🚀 Predict Exam Score"):
    # Ensure columns match training feature names exactly
    input_df = pd.DataFrame(
        [
            {
                "Hours_Studied": hours,
                "Attendance": attendance,
                "Sleep_Hours": sleep,
                "Previous_Scores": previous,
            }
        ]
    )

    with st.spinner("Analyzing student performance..."):
        prediction = model.predict(input_df)[0]

    prediction = max(0, min(prediction, 100))
    score = round(float(prediction), 1)

    # REMOVED ALL INDENTATION SO STREAMLIT RENDERS AS HTML INSTEAD OF A CODE BLOCK
    st.markdown(
        f"""<div class="result-card">
<div class="result-title">Predicted Exam Score</div>
<div class="score">{score}</div>
<div class="small">out of 100</div>
</div>""",
        unsafe_allow_html=True,
    )

    st.markdown("### 📊 Prediction Meter")
    st.progress(score / 100)
    st.markdown("---")

    # -----------------------------
    # Performance Message
    # -----------------------------

    if score >= 90:
        st.balloons()
        st.success(
            "🎉 **Excellent!**\n\nYour academic habits indicate an outstanding performance.\n\nKeep maintaining your consistency."
        )

    elif score >= 80:
        st.success(
            "🌟 **Very Good!**\n\nYou are likely to achieve a high score.\n\nContinue studying regularly."
        )

    elif score >= 70:
        st.info(
            "👍 **Good Performance**\n\nYou are on the right track.\n\nA little more practice can push you above 85."
        )

    elif score >= 60:
        st.warning(
            "⚠️ **Average Performance**\n\nIncrease study hours and improve attendance.\n\nFocus on revision."
        )

    else:
        st.error(
            "🚨 **Performance Needs Improvement**\n\nIncrease study time, attend more classes, sleep properly, and revise previous topics consistently."
        )

    # -----------------------------
    # Suggestions
    # -----------------------------

    st.markdown("---")
    st.subheader("💡 Personalized Suggestions")

    tips = []

    if hours < 15:
        tips.append("📚 Increase study hours to at least **20 hours/week**.")
    if attendance < 75:
        tips.append("🏫 Improve attendance above **80%**.")
    if sleep < 6:
        tips.append("😴 Get at least **7–8 hours** of sleep.")
    if previous < 70:
        tips.append("📝 Revise previous concepts before learning new ones.")

    if len(tips) == 0:
        tips.append("🎯 Excellent! Your current academic habits look balanced.")

    for tip in tips:
        st.write(tip)

    st.markdown("---")
    st.subheader("📈 Input Summary")

    summary = pd.DataFrame(
        {
            "Feature": [
                "Hours Studied",
                "Attendance",
                "Sleep Hours",
                "Previous Score",
            ],
            "Value": [
                hours,
                attendance,
                sleep,
                previous,
            ],
        }
    )

    st.dataframe(summary, use_container_width=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    """<hr>
<div style="text-align:center;color:#4b5563;font-size:15px;font-weight:500;">
🎓 Student Performance Predictor
<br>
Built using <b>Streamlit</b>, <b>Scikit-Learn</b> and <b>Random Forest Regression</b>
</div>""",
    unsafe_allow_html=True,
)