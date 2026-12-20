==================== train_model.py ====================

"""
Diabetes Prediction Project - Model Training Script
University of Sargodha

Expected dataset:
    diabetes_data_upload.csv

The CSV should contain 520 records, 16 input features, and a target column
usually named "class". The script detects common column-name variations.
Run:
    python train_model.py
"""

from pathlib import Path
import re
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "diabetes_data_upload.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Standard feature names used by the Early Stage Diabetes Risk dataset.
FEATURES = [
    "age", "gender", "polyuria", "polydipsia", "sudden_weight_loss",
    "weakness", "polyphagia", "genital_thrush", "visual_blurring",
    "itching", "irritability", "delayed_healing", "partial_paresis",
    "muscle_stiffness", "alopecia", "obesity"
]

ALIASES = {
    "age": ["age"],
    "gender": ["gender", "sex"],
    "polyuria": ["polyuria"],
    "polydipsia": ["polydipsia"],
    "sudden_weight_loss": ["sudden_weight_loss", "sudden weight loss"],
    "weakness": ["weakness"],
    "polyphagia": ["polyphagia"],
    "genital_thrush": ["genital_thrush", "genital thrush"],
    "visual_blurring": ["visual_blurring", "visual blurring"],
    "itching": ["itching"],
    "irritability": ["irritability"],
    "delayed_healing": ["delayed_healing", "delayed healing"],
    "partial_paresis": ["partial_paresis", "partial paresis"],
    "muscle_stiffness": ["muscle_stiffness", "muscle stiffness"],
    "alopecia": ["alopecia"],
    "obesity": ["obesity"],
}
TARGET_ALIASES = ["class", "outcome", "diabetes", "target", "label"]


def normalize_name(value):
    """Make column names comparable despite spaces, capitals, and punctuation."""
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def locate_columns(df):
    """Find dataset columns and return a canonical-name mapping."""
    normalized = {normalize_name(c): c for c in df.columns}
    mapping = {}

    for feature in FEATURES:
        found = None
        for alias in ALIASES[feature]:
            key = normalize_name(alias)
            if key in normalized:
                found = normalized[key]
                break
        if found is None:
            raise ValueError(
                f"Required feature '{feature}' was not found. "
                f"CSV columns are: {list(df.columns)}"
            )
        mapping[feature] = found

    target_col = None
    for alias in TARGET_ALIASES:
        key = normalize_name(alias)
        if key in normalized:
            target_col = normalized[key]
            break
    if target_col is None:
        raise ValueError(
            "Target column not found. Expected a column named class/outcome/target."
        )
    return mapping, target_col


def encode_dataset(df, mapping, target_col):
    """Convert Yes/No and Male/Female values into numeric values."""
    X = pd.DataFrame(index=df.index)

    for feature in FEATURES:
        source_col = mapping[feature]
        series = df[source_col]

        if feature == "age":
            X[feature] = pd.to_numeric(series, errors="coerce")
        elif feature == "gender":
            values = series.astype(str).str.strip().str.lower()
            X[feature] = values.map({
                "male": 1, "m": 1, "female": 0, "f": 0
            })
        else:
            values = series.astype(str).str.strip().str.lower()
            X[feature] = values.map({
                "yes": 1, "y": 1, "1": 1, "true": 1,
                "no": 0, "n": 0, "0": 0, "false": 0
            })

    y_raw = df[target_col].astype(str).str.strip().str.lower()
    y = y_raw.map({
        "positive": 1, "yes": 1, "1": 1, "diabetic": 1,
        "negative": 0, "no": 0, "0": 0, "non-diabetic": 0,
        "non diabetic": 0
    })

    combined = X.copy()
    combined["_target_"] = y
    combined = combined.dropna()

    X_clean = combined[FEATURES].astype(float)
    y_clean = combined["_target_"].astype(int)

    if y_clean.nunique() != 2:
        raise ValueError(
            "The target must contain exactly two classes, such as Positive and Negative."
        )
    return X_clean, y_clean


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place diabetes_data_upload.csv in the same folder as train_model.py."
        )

    raw = pd.read_csv(DATA_PATH)
    column_mapping, target_col = locate_columns(raw)
    X, y = encode_dataset(raw, column_mapping, target_col)

    print(f"Usable records: {len(X)}")
    print(f"Input features: {len(FEATURES)}")
    print("Target distribution:")
    print(y.value_counts().rename(index={0: "Negative", 1: "Positive"}))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=None
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight=None
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    }

    results = []
    saved_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "Algorithm": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
        }
        results.append(metrics)
        saved_models[name] = model

        print("\n" + "=" * 60)
        print(name)
        print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))
        print(classification_report(
            y_test, predictions,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            zero_division=0
        ))

    results_df = pd.DataFrame(results)
    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False, formatters={
        "Accuracy": "{:.4f}".format,
        "Precision": "{:.4f}".format,
        "Recall": "{:.4f}".format,
        "F1 Score": "{:.4f}".format
    }))

    # Save the trained models and metadata for app.py.
    joblib.dump(saved_models, MODEL_DIR / "diabetes_models.joblib")
    joblib.dump(FEATURES, MODEL_DIR / "feature_columns.joblib")
    joblib.dump(column_mapping, MODEL_DIR / "column_mapping.joblib")
    results_df.to_csv(MODEL_DIR / "model_comparison.csv", index=False)

    metadata = {
        "dataset_file": DATA_PATH.name,
        "usable_records": int(len(X)),
        "input_features": FEATURES,
        "target_column": str(target_col),
        "test_size": 0.20,
        "random_state": 42,
        "class_mapping": {"Negative": 0, "Positive": 1}
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nModels saved in: {MODEL_DIR}")
    print("Now run: streamlit run app.py")


if __name__ == "__main__":
    main()


==================== app.py ====================

"""
Diabetes Prediction Web App
Run after training:
    streamlit run app.py

The Decision Tree is displayed with SQUARE nodes:
    rounded=False
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.tree import plot_tree
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "diabetes_models.joblib"
FEATURE_FILE = MODEL_DIR / "feature_columns.joblib"
DATA_FILE = ROOT / "diabetes_data_upload.csv"

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# Dark blue dashboard styling.
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426 0%, #102b4e 55%, #071426 100%);
    color: #f4f7fb;
}
h1, h2, h3 { color: #55b8ff !important; }
div[data-testid="stMetric"] {
    background: #102b4e;
    border: 1px solid #2786d8;
    padding: 16px;
    border-radius: 12px;
}
div[data-testid="stForm"] {
    background: rgba(15, 42, 75, 0.75);
    padding: 18px;
    border: 1px solid #2469a6;
    border-radius: 12px;
}
.stButton > button {
    background: #0878cf;
    color: white;
    border-radius: 9px;
    border: 1px solid #48b5ff;
    font-weight: bold;
}
.stButton > button:hover { background: #0b5da0; color: white; }
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "age", "gender", "polyuria", "polydipsia", "sudden_weight_loss",
    "weakness", "polyphagia", "genital_thrush", "visual_blurring",
    "itching", "irritability", "delayed_healing", "partial_paresis",
    "muscle_stiffness", "alopecia", "obesity"
]

DISPLAY_NAMES = {
    "age": "Age",
    "gender": "Gender",
    "polyuria": "Polyuria",
    "polydipsia": "Polydipsia",
    "sudden_weight_loss": "Sudden Weight Loss",
    "weakness": "Weakness",
    "polyphagia": "Polyphagia",
    "genital_thrush": "Genital Thrush",
    "visual_blurring": "Visual Blurring",
    "itching": "Itching",
    "irritability": "Irritability",
    "delayed_healing": "Delayed Healing",
    "partial_paresis": "Partial Paresis",
    "muscle_stiffness": "Muscle Stiffness",
    "alopecia": "Alopecia",
    "obesity": "Obesity"
}

@st.cache_resource
def load_artifacts():
    if not MODEL_FILE.exists() or not FEATURE_FILE.exists():
        return None, None
    return joblib.load(MODEL_FILE), joblib.load(FEATURE_FILE)

models, loaded_features = load_artifacts()

st.title("🩺 Diabetes Prediction Using Machine Learning")
st.caption("Academic project prototype | University of Sargodha")
st.warning(
    "Medical disclaimer: This application is for educational demonstration only. "
    "It does not diagnose diabetes or replace laboratory tests or advice from a "
    "qualified healthcare professional."
)

if models is None:
    st.error("Trained model files were not found.")
    st.info("First place diabetes_data_upload.csv beside the Python files, then run: python train_model.py")
    st.stop()

# Dataset section
st.header("📁 Dataset Information")
if DATA_FILE.exists():
    try:
        data = pd.read_csv(DATA_FILE)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", f"{len(data):,}")
        c2.metric("Input Features", "16")
        c3.metric("Target Classes", "2")
        with st.expander("Dataset Preview"):
            st.dataframe(data.head(10), use_container_width=True)
        with st.expander("Dataset Summary"):
            st.dataframe(data.describe(include="all").transpose(), use_container_width=True)
    except Exception as error:
        st.warning(f"Dataset preview could not be loaded: {error}")
else:
    st.info("Dataset CSV is not in the project folder. Model prediction can still work.")

# Performance comparison
st.header("📊 Model Performance Comparison")
comparison_file = MODEL_DIR / "model_comparison.csv"
if comparison_file.exists():
    comparison = pd.read_csv(comparison_file)
    display = comparison.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        if col in display:
            display[col] = (display[col] * 100).map(lambda value: f"{value:.2f}%")
    st.dataframe(display, use_container_width=True, hide_index=True)

    numeric_comparison = pd.read_csv(comparison_file).set_index("Algorithm")
    st.bar_chart(numeric_comparison[["Accuracy", "Precision", "Recall", "F1 Score"]])
else:
    st.info("Run train_model.py to generate the model comparison table.")

# Confusion matrix section
st.header("🔎 Confusion Matrix")
algorithm = st.selectbox("Choose algorithm", list(models.keys()))
if DATA_FILE.exists():
    try:
        # Re-create the same held-out split used by train_model.py for display.
        from train_model import locate_columns, encode_dataset
        from sklearn.model_selection import train_test_split

        raw_data = pd.read_csv(DATA_FILE)
        mapping, target_col = locate_columns(raw_data)
        X_all, y_all = encode_dataset(raw_data, mapping, target_col)
        _, X_test, _, y_test = train_test_split(
            X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
        )
        y_pred = models[algorithm].predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"]
        )
        st.dataframe(cm_df, use_container_width=True)

        tn, fp, fn, tp = cm.ravel()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("True Negative", int(tn))
        m2.metric("False Positive", int(fp))
        m3.metric("False Negative", int(fn))
        m4.metric("True Positive", int(tp))

        with st.expander("Classification Report"):
            report = classification_report(
                y_test, y_pred,
                labels=[0, 1],
                target_names=["Negative", "Positive"],
                output_dict=True,
                zero_division=0
            )
            st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
    except Exception as error:
        st.warning(f"Could not create confusion matrix: {error}")

# Decision tree visualisation with square nodes.
st.header("🌳 Decision Tree Visualization")
st.write(
    "The nodes below use a square/rectangular shape. The display is limited to "
    "the first three levels so that labels remain readable. The trained model "
    "itself is not shortened."
)
tree_model = models["Decision Tree"]
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(
    tree_model,
    feature_names=FEATURES,
    class_names=["Negative", "Positive"],
    filled=True,
    rounded=False,       # IMPORTANT: square/rectangular nodes
    max_depth=3,         # display only first levels for readability
    fontsize=8,
    proportion=True,
    ax=ax
)
ax.set_title("Decision Tree (Square Node Layout)", fontsize=16)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# Prediction section
st.header("🧑‍⚕️ Patient Prediction")
st.write("Enter the patient's information and click Predict.")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=40, step=1)
        gender = st.selectbox("Gender", ["Male", "Female"])
        polyuria = st.selectbox("Polyuria", ["No", "Yes"])
        polydipsia = st.selectbox("Polydipsia", ["No", "Yes"])
        sudden_weight_loss = st.selectbox("Sudden Weight Loss", ["No", "Yes"])
        weakness = st.selectbox("Weakness", ["No", "Yes"])
        polyphagia = st.selectbox("Polyphagia", ["No", "Yes"])
        genital_thrush = st.selectbox("Genital Thrush", ["No", "Yes"])
    with col2:
        visual_blurring = st.selectbox("Visual Blurring", ["No", "Yes"])
        itching = st.selectbox("Itching", ["No", "Yes"])
        irritability = st.selectbox("Irritability", ["No", "Yes"])
        delayed_healing = st.selectbox("Delayed Healing", ["No", "Yes"])
        partial_paresis = st.selectbox("Partial Paresis", ["No", "Yes"])
        muscle_stiffness = st.selectbox("Muscle Stiffness", ["No", "Yes"])
        alopecia = st.selectbox("Alopecia", ["No", "Yes"])
        obesity = st.selectbox("Obesity", ["No", "Yes"])

    selected_model = st.selectbox("Prediction Model", list(models.keys()), key="prediction_model")
    submitted = st.form_submit_button("Predict")

if submitted:
    yes_no = lambda value: 1 if value == "Yes" else 0
    input_values = {
        "age": float(age),
        "gender": 1 if gender == "Male" else 0,
        "polyuria": yes_no(polyuria),
        "polydipsia": yes_no(polydipsia),
        "sudden_weight_loss": yes_no(sudden_weight_loss),
        "weakness": yes_no(weakness),
        "polyphagia": yes_no(polyphagia),
        "genital_thrush": yes_no(genital_thrush),
        "visual_blurring": yes_no(visual_blurring),
        "itching": yes_no(itching),
        "irritability": yes_no(irritability),
        "delayed_healing": yes_no(delayed_healing),
        "partial_paresis": yes_no(partial_paresis),
        "muscle_stiffness": yes_no(muscle_stiffness),
        "alopecia": yes_no(alopecia),
        "obesity": yes_no(obesity)
    }
    patient_df = pd.DataFrame([input_values], columns=FEATURES)
    chosen_model = models[selected_model]
    prediction = int(chosen_model.predict(patient_df)[0])

    if prediction == 1:
        st.error("Model Output: Positive class")
    else:
        st.success("Model Output: Negative class")

    if hasattr(chosen_model, "predict_proba"):
        probabilities = chosen_model.predict_proba(patient_df)[0]
        st.write(f"Model-estimated positive-class probability: {probabilities[1] * 100:.2f}%")

    st.caption(
        "This is a machine-learning output based on the training dataset. "
        "It is not a medical diagnosis. Please consult a qualified healthcare professional."
    )

st.divider()
st.caption("Developed as an academic machine-learning project | University of Sargodha")


==================== requirements.txt ====================

streamlit
pandas
numpy
scikit-learn
matplotlib
joblib
