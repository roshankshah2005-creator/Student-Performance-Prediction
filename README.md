# 🎓 Student Performance Predictor

An interactive Machine Learning web application built with **Streamlit** that predicts a student's final exam score based on their academic habits and historical performance. 

The app features a modern **Glassmorphism UI** with an animated gradient background and provides real-time, personalized suggestions to help students improve their academic outcomes.

---

## ✨ Features

* **Real-time Predictions:** Instantly calculates the expected exam score (out of 100) based on user inputs.
* **Machine Learning Powered:** Utilizes a `RandomForestRegressor` trained on over 6,600+ student records.
* **Smart Auto-Training:** The application automatically trains and saves the model (`.pkl`) on the first run if the dataset is present.
* **Premium UI/UX:** Custom CSS styling featuring frosted glass containers, dynamic color-coded text, and animated gradient backgrounds.
* **Actionable Insights:** Provides dynamic, personalized study suggestions based on the specific metrics entered by the user.

---

## 🛠️ Tech Stack

* **Frontend & Framework:** [Streamlit](https://streamlit.io/)
* **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/) (Random Forest)
* **Data Manipulation:** [Pandas](https://pandas.pydata.org/), NumPy
* **Model Serialization:** Joblib
* **Styling:** Custom CSS (Glassmorphism, CSS Animations)

---

## 📂 Project Structure

```text
student-performance-prediction/
│
├── app.py                              # Main Streamlit application script
├── requirements.txt                    # Project dependencies
├── data/
│   └── StudentPerformanceFactors.csv   # Dataset used for training
├── notebooks/                          # Jupyter notebooks and experimental models
│   ├── model/                          # Directory containing serialized model artifacts
│   │   ├── encoders.pkl                # Saved encoders/scalers for data preprocessing
│   │   ├── features.pkl                # Saved feature names/order for the model
│   │   └── student_model.pkl           # Saved Machine Learning model
│   └── student_performance.ipynb       # Main notebook for data exploration and training
└── README.md                           # Project documentation
