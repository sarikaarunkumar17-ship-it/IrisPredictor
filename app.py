import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Iris Flower Predictor")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")

st.title("🌸 Iris Flower Predictor")
st.write("Flower measurements enter panni species predict pannunga.")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.8)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal Length", 1.0, 7.0, 4.3)
petal_width = st.slider("Petal Width", 0.1, 2.6, 1.3)

if st.button("Predict"):
    try:
        model = load_model()

        inputs = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=[
                "sepal length (cm)",
                "sepal width (cm)",
                "petal length (cm)",
                "petal width (cm)"
            ]
        )

        prediction = model.predict(inputs.to_numpy())[0]
        probability = model.predict_proba(inputs.to_numpy())[0].max()

        species = ["Setosa", "Versicolor", "Virginica"]

        st.success(f"Predicted Species: {species[prediction]}")
        st.metric("Estimated Probability", f"{probability:.2%}")

    except FileNotFoundError:
        st.error("model.joblib file missing. Project folder check pannunga.")

st.caption("Educational project trained on the Iris dataset.")