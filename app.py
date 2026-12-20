
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo

st.set_page_config(page_title="Diabetes Risk Prediction")

st.title("Early Stage Diabetes Risk Prediction")
st.write("Group 8 - Artificial Intelligence Project")

@st.cache_resource
def train_model():
    data = fetch_ucirepo(id=529)
    X = data.data.features.copy()
    y = data.data.targets.iloc[:, 0].astype(str).str.strip().str.lower()

    X.columns = X.columns.str.strip().str.lower().str.replace(" ", "_")
    X["age"] = pd.to_numeric(X["age"], errors="coerce")
    y = y.map({"positive": 1, "negative": 0})

    valid = y.notna() & X["age"].notna()
    X = X.loc[valid]
    y = y.loc[valid]

    X = pd.get_dummies(X, drop_first=True, dtype=int)
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X, y)
    return model, X.columns.tolist()

model, feature_columns = train_model()

st.subheader("Enter Patient Information")

age = st.number_input("Age", min_value=1, max_value=100, value=30)

questions = {
    "gender": "Gender",
    "polyuria": "Polyuria (Excessive urination)",
    "polydipsia": "Polydipsia (Excessive thirst)",
    "sudden_weight_loss": "Sudden weight loss",
    "weakness": "Weakness",
    "polyphagia": "Excessive hunger",
    "genital_thrush": "Genital thrush",
    "visual_blurring": "Visual blurring",
    "itching": "Itching",
    "irritability": "Irritability",
    "delayed_healing": "Delayed healing",
    "partial_paresis": "Partial paresis",
    "muscle_stiffness": "Muscle stiffness",
    "alopecia": "Hair loss",
    "obesity": "Obesity"
}

answers = {}
for column, question in questions.items():
    if column == "gender":
        answers[column] = st.selectbox(question, ["Male", "Female"])
    else:
        answers[column] = st.selectbox(question, ["No", "Yes"])

if st.button("Predict Diabetes Risk"):
    input_data = {"age": age}

    for column, answer in answers.items():
        if column == "gender":
            input_data[column + "_Male"] = int(answer == "Male")
        else:
            input_data[column + "_Yes"] = int(answer == "Yes")

    input_df = pd.DataFrame([input_data])
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("Prediction: Positive")
    else:
        st.success("Prediction: Negative")

    st.warning(
        "Educational project only. This result is not a medical diagnosis."
    )
