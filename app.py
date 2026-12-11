import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Student Grade Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load Dataset and Model
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "student_data.csv")
model = joblib.load(BASE_DIR / "student_grade_model.pkl")

# Input Columns
X = df.drop("G3", axis=1)

# Title
st.title("🎓 Student Final Grade Prediction")
st.write("Enter Student Details to Predict Final Grade")

st.divider()

# Categories
categories = {
    col: sorted(X[col].dropna().astype(str).unique().tolist())
    for col in X.select_dtypes(include=["object", "category"]).columns
}

# Input Form
with st.form("student_form"):

    st.subheader("Student Details")

    input_data = {}

    cols = st.columns(3)

    for i, col in enumerate(X.columns):

        with cols[i % 3]:

            if col in categories:

                input_data[col] = st.selectbox(
                    col,
                    categories[col]
                )

            else:

                default = float(X[col].median())

                input_data[col] = st.number_input(
                    col,
                    value=default
                )

    submitted = st.form_submit_button(
        "Predict Student Grade",
        use_container_width=True
    )

# Prediction
if submitted:

    try:

        input_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        prediction = model.predict(input_df)

        st.success("Prediction Successful!")

        st.metric(
            "Predicted Final Grade",
            f"{float(prediction[0]):.2f} / 20"
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")