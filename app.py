import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# 1. Project directory
BASE_DIR = Path(__file__).resolve().parent

# 2. Page configuration
st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="🎓",
    layout="centered"
)

# 3. Load trained model
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model.pkl")

# Check whether the model exists
if not (BASE_DIR / "model.pkl").exists():
    st.error("Model not found. Run save_model.py first.")
    st.stop()

model = load_model()

# 4. Application heading
st.title("🎓 Student Marks Predictor")

st.write(
    "Predict examination marks based on study hours "
    "using Machine Learning."
)

st.success("Machine Learning model loaded successfully!")

# 5. Receive user input
hours = st.slider(
    "Select your study hours",
    min_value=1.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

# 6. Generate prediction
if st.button("Predict Marks"):

    student = pd.DataFrame({
        "Hours": [hours]
    })

    prediction = model.predict(student)[0]

    prediction = max(0, min(100, prediction))

    st.session_state["prediction"] = prediction
    st.session_state["predicted_hours"] = hours

# 7. Display prediction
if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]
    predicted_hours = st.session_state["predicted_hours"]

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Study Hours",
            f"{predicted_hours} hrs"
        )

    with col2:
        st.metric(
            "Predicted Marks",
            f"{prediction:.2f}/100"
        )

    st.progress(float(prediction / 100))

# 8. Display regression graph
st.divider()

st.subheader("Regression Visualization")

graph_path = BASE_DIR / "regression.png"

if graph_path.exists():
    st.image(
        str(graph_path),
        caption="Linear Regression Model"
    )
else:
    st.info(
        "Run train_model.py to generate the regression graph."
    )

# 9. Display dataset
st.subheader("Training Source Dataset")

data = pd.read_csv(BASE_DIR / "student_data.csv")

st.dataframe(data)

# 10. Sidebar
st.sidebar.title("About the Project")

st.sidebar.write("Algorithm: Linear Regression")

st.sidebar.write("Language: Python")

st.sidebar.write("Framework: Streamlit")

st.sidebar.write("Developer: Sneha Ponduri")

# 11. Disclaimer
st.caption(
    "Educational project using synthetic data. "
    "Predictions are not guaranteed examination results."
)