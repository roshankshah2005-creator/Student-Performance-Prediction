import os
import joblib
import pandas as pd
import gradio as gr
from sklearn.ensemble import RandomForestRegressor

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

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass

    if not os.path.exists(DATA_PATH):
        print(f"❌ Dataset not found! Please place `StudentPerformanceFactors.csv` inside `{BASE_DIR}` or `{os.path.join(BASE_DIR, 'data')}`")
        return None

    df = pd.read_csv(DATA_PATH)

    X = df[["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores"]]
    y = df["Exam_Score"]

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    return model

model = load_or_train_model()

# --------------------------------------------------
# PREDICTION LOGIC
# --------------------------------------------------

def predict_score(hours, sleep, attendance, previous):
    if model is None:
        return "<h3>Model not trained. Missing dataset.</h3>", "", "", pd.DataFrame()

    input_df = pd.DataFrame(
        [{
            "Hours_Studied": hours,
            "Attendance": attendance,
            "Sleep_Hours": sleep,
            "Previous_Scores": previous,
        }]
    )

    prediction = model.predict(input_df)[0]
    prediction = max(0, min(prediction, 100))
    score = round(float(prediction), 1)

    # 1. HTML Result Card
    result_html = f"""
    <div style="background: rgba(255, 255, 255, 0.85); backdrop-filter: blur(16px); 
                border: 1px solid rgba(200, 200, 200, 0.5); padding: 40px; 
                border-radius: 24px; box-shadow: 0 15px 35px rgba(0, 0, 0, 0.1); 
                text-align: center; margin: 20px auto; max-width: 400px;">
        <div style="font-size: 1.4rem; font-weight: 700; color: #334155; 
                    text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 10px;">
            Predicted Exam Score
        </div>
        <div style="font-size: 85px; font-weight: 800; 
                    background: linear-gradient(135deg, #10b981, #0ea5e9);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent; 
                    margin-bottom: 5px; line-height: 1.1; 
                    filter: drop-shadow(0px 8px 12px rgba(16, 185, 129, 0.25));">
            {score}
        </div>
        <div style="font-size: 18px; color: #0284c7; font-weight: 700; 
                    letter-spacing: 2px; text-transform: uppercase; margin-top: 5px;">
            out of 100
        </div>
        <div style="width: 100%; background-color: #e2e8f0; border-radius: 8px; margin-top: 20px; height: 10px;">
            <div style="width: {score}%; background: linear-gradient(135deg, #10b981, #0ea5e9); height: 10px; border-radius: 8px;"></div>
        </div>
    </div>
    """

    # 2. Performance Message
    if score >= 90:
        message = "🎉 **Excellent!**\n\nYour academic habits indicate an outstanding performance.\n\nKeep maintaining your consistency."
    elif score >= 80:
        message = "🌟 **Very Good!**\n\nYou are likely to achieve a high score.\n\nContinue studying regularly."
    elif score >= 70:
        message = "👍 **Good Performance**\n\nYou are on the right track.\n\nA little more practice can push you above 85."
    elif score >= 60:
        message = "⚠️ **Average Performance**\n\nIncrease study hours and improve attendance.\n\nFocus on revision."
    else:
        message = "🚨 **Performance Needs Improvement**\n\nIncrease study time, attend more classes, sleep properly, and revise previous topics consistently."

    # 3. Personalized Suggestions
    tips = []
    if hours < 15:
        tips.append("- 📚 Increase study hours to at least **20 hours/week**.")
    if attendance < 75:
        tips.append("- 🏫 Improve attendance above **80%**.")
    if sleep < 6:
        tips.append("- 😴 Get at least **7–8 hours** of sleep.")
    if previous < 70:
        tips.append("- 📝 Revise previous concepts before learning new ones.")

    if not tips:
        tips.append("🎯 Excellent! Your current academic habits look balanced.")
    
    tips_md = "### 💡 Personalized Suggestions\n" + "\n".join(tips)

    # 4. Input Summary
    summary = pd.DataFrame({
        "Feature": ["Hours Studied", "Attendance (%)", "Sleep Hours", "Previous Score"],
        "Value": [hours, attendance, sleep, previous]
    })

    return result_html, message, tips_md, summary

# --------------------------------------------------
# GRADIO UI (Blocks)
# --------------------------------------------------

custom_css = """
.title-text {
    background: linear-gradient(135deg, #4338ca, #ec4899, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 56px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 10px;
}
.subtitle-text {
    text-align: center;
    color: #4b5563;
    font-size: 1.15rem;
    font-weight: 600;
    margin-bottom: 40px;
}
button.primary {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%) !important;
    border: none !important;
    color: white !important;
    font-size: 20px !important;
    font-weight: bold !important;
    border-radius: 12px !important;
    padding: 15px !important;
    transition: transform 0.2s !important;
}
button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(236, 72, 153, 0.4) !important;
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.HTML(
        """
        <div class="title-text">🎓 Student Performance Predictor</div>
        <div class="subtitle-text">Predict the expected exam score using important academic factors.</div>
        """
    )
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📚 Study")
            hours_in = gr.Number(label="Hours Studied", value=20, minimum=0, maximum=50)
            sleep_in = gr.Number(label="Sleep Hours", value=7, minimum=0, maximum=12)
            
        with gr.Column():
            gr.Markdown("### 🏫 Academic")
            attendance_in = gr.Number(label="Attendance (%)", value=80, minimum=0, maximum=100)
            previous_in = gr.Number(label="Previous Score", value=75, minimum=0, maximum=100)

    predict_btn = gr.Button("🚀 Predict Exam Score", variant="primary")

    with gr.Column(visible=False) as results_col:
        score_out = gr.HTML()
        
        with gr.Box() if hasattr(gr, "Box") else gr.Group():
            msg_out = gr.Markdown()
        
        gr.Markdown("---")
        tips_out = gr.Markdown()
        
        gr.Markdown("---")
        gr.Markdown("### 📈 Input Summary")
        summary_out = gr.Dataframe(headers=["Feature", "Value"], interactive=False)
        
    gr.HTML(
        """
        <hr>
        <div style="text-align:center;color:#4b5563;font-size:15px;font-weight:500;">
            🎓 Student Performance Predictor<br>
            Built using <b>Gradio</b>, <b>Scikit-Learn</b> and <b>Random Forest Regression</b>
        </div>
        """
    )

    def on_predict(*args):
        # Call the logic function and return UI updates
        h, m, t, s = predict_score(*args)
        # Update visibility of the results column
        return gr.update(visible=True), h, m, t, s

    predict_btn.click(
        fn=on_predict,
        inputs=[hours_in, sleep_in, attendance_in, previous_in],
        outputs=[results_col, score_out, msg_out, tips_out, summary_out]
    )

if __name__ == "__main__":
    demo.launch()
