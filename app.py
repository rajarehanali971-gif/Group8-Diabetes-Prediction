import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# ==========================================
# DARK THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1c, #101d38, #080d1c);
    color: white;
}
h1, h2, h3 {
    color: #35aaff !important;
}
p, label, span {
    color: white;
}
div[data-testid="stMetric"] {
    background: #102b55;
    border: 1px solid #278cff;
    padding: 18px;
    border-radius: 12px;
}
.stButton>button {
    background: #1265c5;
    color: white;
    border-radius: 10px;
    border: 1px solid #48a5ff;
}
.stButton>button:hover {
    background: #d62940;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# TITLE
# ==========================================

st.markdown(
    "<h1 style='text-align:center;'>🩺 DIABETES PREDICTION SYSTEM</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Machine Learning Based Diabetes Risk Prediction</p>",
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("diabetes_data_upload.csv")

try:
    df = load_data()
except Exception:
    st.error(
        "Dataset not found! Please upload diabetes_data_upload.csv "
        "in the same GitHub repository as app.py."
    )
    uploaded_file = st.file_uploader("Upload Diabetes Dataset CSV", type=["csv"])
    if uploaded_file is None:
        st.stop()
    df = pd.read_csv(uploaded_file)

df.columns = df.columns.str.strip().str.lower()

# ==========================================
# FIND TARGET COLUMN
# ==========================================

possible_targets = ["class", "outcome", "diabetes", "target"]

target = next(
    (col for col in possible_targets if col in df.columns),
    None
)

if target is None:
    st.error("Target column not found. Expected class or outcome column.")
    st.stop()

# ==========================================
# DATA PREPROCESSING
# ==========================================

df = df.dropna().copy()

X = df.drop(columns=[target])
y = df[target].astype(str).str.strip()

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000
    )
}

trained_models = {}
results = {}
predictions = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    trained_models[name] = pipeline
    predictions[name] = y_pred

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred, zero_division=0
        )
    }

# ==========================================
# DATASET INFORMATION
# ==========================================

st.markdown("## 📁 Dataset Information")

c1, c2, c3 = st.columns(3)

c1.metric("Total Records", len(df))
c2.metric("Total Features", len(X.columns))
c3.metric("Target Classes", y.nunique())

st.markdown("### 📊 Class Distribution")

class_counts = y.value_counts()

fig, ax = plt.subplots(figsize=(8, 4))
class_counts.plot(kind="bar", ax=ax)
ax.set_title("Positive vs Negative Records")
ax.set_xlabel("Diabetes Class")
ax.set_ylabel("Number of Records")
plt.xticks(rotation=0)
st.pyplot(fig)
plt.close(fig)

st.markdown("### 📋 Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.markdown("### 📑 Dataset Summary")
st.dataframe(df.describe(include="all").T, use_container_width=True)

# ==========================================
# MODEL COMPARISON
# ==========================================

st.divider()
st.markdown("## 🤖 Comparison of Three Algorithms")

results_df = pd.DataFrame(results).T

st.dataframe(
    (results_df * 100).round(2).astype(str) + "%",
    use_container_width=True
)

st.markdown("### 📈 Performance Graph")

fig, ax = plt.subplots(figsize=(11, 5))
results_df.plot(kind="bar", ax=ax)

ax.set_title("Machine Learning Model Performance")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.1)
ax.legend(loc="lower right")
plt.xticks(rotation=0)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# ==========================================
# DECISION TREE VISUALIZATION
# ==========================================

st.divider()
st.markdown("## 🌳 Decision Tree Visualization")

tree_pipeline = trained_models["Decision Tree"]

tree_classifier = tree_pipeline.named_steps["classifier"]
tree_preprocessor = tree_pipeline.named_steps["preprocessor"]

X_train_transformed = tree_preprocessor.transform(X_train)

feature_names = tree_preprocessor.get_feature_names_out()

fig, ax = plt.subplots(figsize=(18, 9))

plot_tree(
    tree_classifier,
    feature_names=feature_names,
    class_names=[str(c) for c in label_encoder.classes_],
    filled=True,
    rounded=False,
    max_depth=3,
    fontsize=8,
    proportion=True,
    ax=ax
)

ax.set_title("Decision Tree Classification", fontsize=16)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Decision Tree is displayed up to depth 3 for better visibility. "
    "The complete trained model is used for predictions."
)

# ==========================================
# CONFUSION MATRIX
# ==========================================

st.divider()
st.markdown("## 🔍 Confusion Matrix")

selected_model = st.selectbox(
    "Choose Algorithm",
    list(trained_models.keys())
)

selected_predictions = predictions[selected_model]

cm = confusion_matrix(
    y_test,
    selected_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted Negative", "Predicted Positive"],
    yticklabels=["Actual Negative", "Actual Positive"],
    linewidths=1,
    linecolor="black",
    ax=ax
)

ax.set_title(selected_model + " Confusion Matrix")
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# ==========================================
# CONFUSION MATRIX VALUES
# ==========================================

st.markdown("### 📊 Confusion Matrix Values")

cm_df = pd.DataFrame(
    cm,
    index=["Actual Negative", "Actual Positive"],
    columns=["Predicted Negative", "Predicted Positive"]
)

st.dataframe(cm_df, use_container_width=True)

a, b, c, d = st.columns(4)

a.metric("True Negative", tn)
b.metric("False Positive", fp)
c.metric("False Negative", fn)
d.metric("True Positive", tp)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

st.markdown("### 📋 Classification Report")

report = classification_report(
    y_test,
    selected_predictions,
    labels=[0, 1],
    target_names=[str(c) for c in label_encoder.classes_],
    output_dict=True,
    zero_division=0
)

st.dataframe(
    pd.DataFrame(report).T.round(3),
    use_container_width=True
)

# ==========================================
# PATIENT PREDICTION
# ==========================================

st.divider()
st.markdown("## 🧑‍⚕️ Patient Diabetes Prediction")

st.write("Enter the patient's information below.")

with st.form("patient_form"):

    user_input = {}

    cols = st.columns(2)

    for i, feature in enumerate(X.columns):

        with cols[i % 2]:

            if feature in numeric_features:

                if feature == "age":
                    user_input[feature] = st.number_input(
                        "Age",
                        min_value=1,
                        max_value=120,
                        value=40
                    )
                else:
                    user_input[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=float(X[feature].median())
                    )

            else:

                options = sorted(
                    X[feature].dropna().astype(str).unique().tolist()
                )

                user_input[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options
                )

    algorithm = st.selectbox(
        "Select Prediction Algorithm",
        list(trained_models.keys()),
        key="prediction_algorithm"
    )

    submitted = st.form_submit_button("🔍 Predict Diabetes")

if submitted:

    input_df = pd.DataFrame([user_input])

    prediction = trained_models[algorithm].predict(input_df)[0]

    predicted_class = label_encoder.inverse_transform([prediction])[0]

    st.markdown("### Prediction Result")

    if str(predicted_class).lower() in ["positive", "yes", "1"]:
        st.error("Prediction: Positive")
    else:
        st.success("Prediction: Negative")

    st.info(
        f"Selected Algorithm: {algorithm}"
    )

    st.warning(
        "This result is an experimental machine learning prediction, "
        "not a medical diagnosis. Please consult a qualified healthcare professional."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#35aaff;">
<h3>Diabetes Prediction System</h3>
<p>University of Sargodha</p>
<p>Developed By: Farhan, Danish and Raja Rehan</p>
<p>Machine Learning Academic Project</p>
</div>
""", unsafe_allow_html=True)
