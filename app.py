import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Group 8 | Diabetes AI",
    page_icon="🩺",
    layout="wide"
)

# ---------------- DARK THEME ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#070B16,#101A30,#080D19);
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #0B1220;
    border-right: 1px solid #263957;
}
h1,h2,h3 {
    color: #60A5FA !important;
}
p,label {
    color: #E2E8F0 !important;
}
div[data-testid="stMetric"] {
    background: #14213A;
    border: 1px solid #31517C;
    padding: 18px;
    border-radius: 14px;
}
.stButton>button {
    background: linear-gradient(90deg,#2563EB,#DC2626);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 22px;
}
.stButton>button:hover {
    border: 1px solid white;
    color: white;
}
div[data-baseweb="tab-list"] {
    gap: 8px;
}
div[data-baseweb="tab"] {
    background: #17243A;
    border-radius: 8px;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
# 🩺 DIABETES AI PREDICTION SYSTEM
### GROUP 8 | Artificial Intelligence Healthcare Project
**Smart Diabetes Risk Prediction using Machine Learning**
""")

st.caption("Developed by: Farhan | Danish | Rajarihan")

# ---------------- DATASET ----------------

@st.cache_data
def load_uci_data():
    dataset = fetch_ucirepo(id=529)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    df = pd.concat([X, y], axis=1)
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    target_candidates = [
        c for c in df.columns
        if c in ["class", "target", "outcome"]
    ]

    if not target_candidates:
        raise ValueError("Target column not found.")

    target_col = target_candidates[0]
    df = df.rename(columns={target_col: "outcome"})

    df["outcome"] = df["outcome"].astype(str).str.strip().str.lower()
    df["outcome"] = df["outcome"].replace({
        "positive": "Positive",
        "negative": "Negative",
        "1": "Positive",
        "0": "Negative"
    })

    df = df[df["outcome"].isin(["Positive", "Negative"])]
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["age", "outcome"])

    for col in df.columns:
        if col not in ["age", "outcome"]:
            df[col] = df[col].astype(str).str.strip().str.title()

    return df

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("## 🩺 GROUP 8")
st.sidebar.markdown("### Diabetes AI Dashboard")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "Upload dataset CSV (optional)",
    type=["csv"]
)

@st.cache_resource
def train_models(data):
    feature_cols = [c for c in data.columns if c != "outcome"]
    X = data[feature_cols]
    y = data["outcome"]

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [
        c for c in feature_cols if c not in numeric_cols
    ]

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    algorithms = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000
        )
    }

    models = {}
    results = []

    for name, algorithm in algorithms.items():
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", algorithm)
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        models[name] = model

        results.append({
            "Algorithm": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions,
                pos_label="Positive", zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions,
                pos_label="Positive", zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions,
                pos_label="Positive", zero_division=0
            )
        })

    return (
        models, pd.DataFrame(results),
        X_test, y_test, feature_cols
    )

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df.columns = [
            str(c).strip().lower().replace(" ", "_")
            for c in df.columns
        ]
        if "outcome" not in df.columns:
            if "class" in df.columns:
                df = df.rename(columns={"class": "outcome"})
            else:
                st.error("CSV must contain a class or outcome column.")
                st.stop()

        df["outcome"] = df["outcome"].astype(str).str.strip().str.title()
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df = df.dropna(subset=["age", "outcome"])

    else:
        df = load_uci_data()

    if not {"Positive", "Negative"}.issubset(set(df["outcome"].unique())):
        st.error("Dataset must contain both Positive and Negative classes.")
        st.stop()

    models, results, X_test, y_test, feature_cols = train_models(df)

except Exception as error:
    st.error("Dataset or model loading failed.")
    st.warning(str(error))
    st.info("Please check your internet connection or upload a valid CSV dataset.")
    st.stop()

# ---------------- TABS ----------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 Prediction",
    "📊 Model Comparison",
    "📁 Dataset Information",
    "ℹ️ About Project"
])

# ---------------- TAB 1 ----------------

with tab1:
    st.header("🩺 Patient Diabetes Risk Prediction")
    st.write("Enter patient information below.")

    selected_model = st.selectbox(
        "Select AI Algorithm",
        list(models.keys())
    )

    with st.form("patient_form"):
        st.subheader("Patient Information")

        user_values = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(feature_cols):
            container = col1 if i % 2 == 0 else col2

            with container:
                if feature == "age":
                    user_values[feature] = st.number_input(
                        "Patient Age",
                        min_value=1,
                        max_value=120,
                        value=40
                    )

                elif feature == "gender":
                    user_values[feature] = st.selectbox(
                        "Gender",
                        ["Male", "Female"]
                    )

                else:
                    user_values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        ["No", "Yes"]
                    )

        submitted = st.form_submit_button(
            "🔍 Predict Diabetes Risk",
            use_container_width=True
        )

    if submitted:
        patient = pd.DataFrame(
            [user_values],
            columns=feature_cols
        )

        prediction = models[selected_model].predict(patient)[0]
        probabilities = models[selected_model].predict_proba(patient)[0]
        classes = list(models[selected_model].classes_)
        positive_probability = probabilities[classes.index("Positive")]

        st.markdown("---")
        st.subheader("Prediction Result")

        c1, c2 = st.columns(2)

        with c1:
            if prediction == "Positive":
                st.error("⚠️ Positive Prediction")
            else:
                st.success("✅ Negative Prediction")

        with c2:
            st.metric(
                "Model Positive Probability",
                f"{positive_probability * 100:.2f}%"
            )

        st.caption(
            "This is an educational machine-learning prediction, "
            "not a medical diagnosis. Consult a qualified healthcare professional."
        )

# ---------------- TAB 2 ----------------

with tab2:
    st.header("📊 Comparison of Three Algorithms")
    st.write("Performance measured on the held-out test dataset.")

    display_results = results.copy()

    for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        display_results[col] = (
            display_results[col] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📈 Performance Graph")

    fig, ax = plt.subplots(figsize=(10, 4))
    results.set_index("Algorithm")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ].plot(kind="bar", ax=ax)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("Algorithm")
    ax.set_title("Machine Learning Model Performance")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("🏆 Best Model")
    best_model = results.loc[
        results["F1 Score"].idxmax(), "Algorithm"
    ]
    st.success(f"Best model by F1 Score: {best_model}")

    st.subheader("Confusion Matrix")

    matrix_model = st.selectbox(
        "Choose algorithm",
        list(models.keys()),
        key="matrix_model"
    )

    matrix_predictions = models[matrix_model].predict(X_test)

    cm = confusion_matrix(
        y_test,
        matrix_predictions,
        labels=["Negative", "Positive"]
    )

    matrix_df = pd.DataFrame(
        cm,
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    st.dataframe(matrix_df, use_container_width=True)

    tn, fp, fn, tp = cm.ravel()

    a, b, c, d = st.columns(4)
    a.metric("True Negative", int(tn))
    b.metric("False Positive", int(fp))
    c.metric("False Negative", int(fn))
    d.metric("True Positive", int(tp))

    st.subheader("Classification Report")
    st.text(
        classification_report(
            y_test,
            matrix_predictions,
            labels=["Negative", "Positive"],
            zero_division=0
        )
    )

# ---------------- TAB 3 ----------------

with tab3:
    st.header("📁 Dataset Information")

    a, b, c = st.columns(3)
    a.metric("Total Records", len(df))
    b.metric("Total Features", len(feature_cols))
    c.metric("Target Classes", df["outcome"].nunique())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Class Distribution")
    distribution = df["outcome"].value_counts()

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    distribution.plot(kind="bar", ax=ax2)
    ax2.set_title("Positive vs Negative Records")
    ax2.set_ylabel("Number of Records")
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.subheader("Dataset Summary")
    st.write(df.describe(include="all").T)

    st.download_button(
        "⬇️ Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_dataset.csv",
        mime="text/csv"
    )

# ---------------- TAB 4 ----------------

with tab4:
    st.header("ℹ️ About This Project")

    st.markdown("""
    ### AI Based Diabetes Risk Prediction

    **Group:** 8

    **Group Members:**
    - Farhan
    - Danish
    - Rajarihan

    ### Project Objectives
    - Study diabetes-related patient symptoms.
    - Apply machine learning classification algorithms.
    - Compare model performance.
    - Display educational diabetes risk predictions.

    ### Algorithms Used
    1. Decision Tree
    2. Random Forest
    3. Logistic Regression

    ### Evaluation Metrics
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - Confusion Matrix

    ### Future Scope
    - Larger clinical datasets.
    - External validation.
    - Improved healthcare decision support.
    """)

    st.info(
        "This application is an academic project. "
        "It is not a substitute for professional medical diagnosis."
    )

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<center>💙 GROUP 8 | AI DIABETES PREDICTION PROJECT</center>",
    unsafe_allow_html=True
)
