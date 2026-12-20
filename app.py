
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

st.set_page_config(
    page_title="Group 8 Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("Early Stage Diabetes Risk Prediction")
st.subheader("Group 8 | Farhan, Danish & Raja Rehan")
st.warning(
    "Educational project only. This AI prediction is not a medical diagnosis."
)

@st.cache_resource
def prepare_models():

    dataset = fetch_ucirepo(id=529)

    X = dataset.data.features.copy()
    y = dataset.data.targets.iloc[:, 0].astype(str).str.strip().str.lower()

    X.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in X.columns
    ]

    if "age" in X.columns:
        X["age"] = pd.to_numeric(X["age"], errors="coerce")

    y = y.map({"positive": 1, "negative": 0})

    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid].astype(int)

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20,
        random_state=42, stratify=y
    )

    algorithms = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    }

    trained = {}
    results = []
    predictions = {}

    for name, algorithm in algorithms.items():

        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", algorithm)
        ])

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        trained[name] = model
        predictions[name] = pred

        results.append({
            "Algorithm": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0)
        })

    return X, y, X_test, y_test, trained, predictions, pd.DataFrame(results)

with st.spinner("Training all three Machine Learning models..."):
    X, y, X_test, y_test, models, predictions, results = prepare_models()

st.success("All three models trained successfully!")

tab1, tab2, tab3 = st.tabs([
    "Diabetes Prediction",
    "Model Comparison",
    "Dataset Information"
])

with tab1:

    st.header("Patient Information")

    inputs = {}

    with st.form("patient_form"):

        col1, col2 = st.columns(2)

        for i, feature in enumerate(X.columns):

            options = X[feature].dropna().unique().tolist()

            if feature == "age":
                with col1:
                    inputs[feature] = st.number_input(
                        "Age", min_value=1, max_value=100, value=35
                    )

            elif len(options) <= 10:
                with (col1 if i % 2 == 0 else col2):
                    inputs[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        sorted(options, key=str)
                    )

            else:
                with (col1 if i % 2 == 0 else col2):
                    inputs[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        sorted(options, key=str)
                    )

        selected_model = st.selectbox(
            "Select Machine Learning Algorithm",
            list(models.keys())
        )

        submitted = st.form_submit_button(
            "Predict Diabetes Risk",
            use_container_width=True
        )

    if submitted:

        patient = pd.DataFrame([inputs], columns=X.columns)

        prediction = models[selected_model].predict(patient)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Positive Class Predicted")
            st.write(
                "The model predicts the Positive class. "
                "Please consult a healthcare professional for proper testing."
            )
        else:
            st.success("Negative Class Predicted")
            st.write(
                "The model predicts the Negative class. "
                "This does not rule out diabetes."
            )

        st.info("Algorithm used: " + selected_model)

with tab2:

    st.header("Comparison of Three Algorithms")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1 Score": "{:.3f}"
        }),
        use_container_width=True
    )

    st.subheader("Performance Graph")
    st.bar_chart(
        results.set_index("Algorithm")
    )

    selected = st.selectbox(
        "Select model for Confusion Matrix",
        list(models.keys())
    )

    cm = confusion_matrix(
        y_test, predictions[selected], labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticklabels(["Negative", "Positive"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(selected + " Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center")

    st.pyplot(fig)
    st.subheader("Confusion Matrix Values")

    st.dataframe(
      pd.DataFrame(
        cm,
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )
)
    st.subheader("Classification Report")

     st.text(
        classification_report(
            y_test,
            predictions[selected],
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

with tab3:

    st.header("Dataset Information")

    st.write("Dataset: UCI Early Stage Diabetes Risk Prediction")

    st.metric("Total Records", len(X))
    st.metric("Input Features", X.shape[1])

    st.subheader("First Five Records")
    st.dataframe(X.head())

    st.subheader("Class Distribution")
    st.bar_chart(
        y.value_counts().rename(
            index={0: "Negative", 1: "Positive"}
        )
    )

    st.markdown(
        "[UCI Dataset Source](https://archive.ics.uci.edu/dataset/529/early)"
    )
