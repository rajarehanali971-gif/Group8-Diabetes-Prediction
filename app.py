
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Diabetes AI Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROFESSIONAL THEME
# ==========================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background-color: #0B1724;
    color: #EAF2F8;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #14283A;
}

/* MAIN TITLE */

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #40E0D0;
}

.subtitle {
    color: #A9BBC9;
    font-size: 15px;
}

/* QUESTION LABELS - FEROZI */

.stApp [data-testid="stWidgetLabel"] p {
    color: #40E0D0 !important;
    font-weight: 600 !important;
}

/* AGE INPUT - BLACK TEXT */

.stApp input {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    -webkit-text-fill-color: #000000 !important;
}

/* DROPDOWN SELECTED VALUE - BLACK */

.stApp [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
}

.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* DROPDOWN OPTIONS - BLACK */

[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="popover"] li,
[data-baseweb="popover"] li span {
    color: #000000 !important;
    background-color: #FFFFFF !important;
}

/* SECTION HEADINGS - FEROZI */

.stApp h1,
.stApp h2,
.stApp h3 {
    color: #40E0D0 !important;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background-color: #14283A;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #25445B;
}

[data-testid="stMetricLabel"] {
    color: #40E0D0 !important;
}

[data-testid="stMetricValue"] {
    color: #40E0D0 !important;
}

/* BUTTONS */

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #18B7A0;
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 12px 22px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #119681;
}

/* SIDEBAR TEXT */

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #40E0D0 !important;
}

/* RADIO BUTTON LABELS */

.stRadio label {
    color: #40E0D0 !important;
}

/* DIVIDER */

hr {
    border-color: #25445B;
}

/* PROGRESS BAR */

.stProgress > div > div > div {
    background-color: #40E0D0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD AI MODEL
# ==========================================

@st.cache_resource
def train_model():

    data = fetch_ucirepo(id=529)

    X = data.data.features.copy()
    y = data.data.targets.iloc[:, 0].copy()

    X.columns = (
        X.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    y = y.astype(str).str.strip().str.lower()

    y = y.map({
        "positive": 1,
        "negative": 0
    })

    X["age"] = pd.to_numeric(
        X["age"], errors="coerce"
    )

    valid = y.notna()

    X = X.loc[valid].copy()
    y = y.loc[valid].astype(int)

    X["age"] = X["age"].fillna(
        X["age"].median()
    )

    for col in X.columns:

        if col != "age":

            X[col] = (
                X[col]
                .fillna(X[col].mode().iloc[0])
                .astype(str)
                .str.strip()
            )

    X_encoded = pd.get_dummies(
        X,
        drop_first=False,
        dtype=int
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_encoded, y)

    return model, X_encoded.columns.tolist(), X, y


# ==========================================
# INITIALIZE MODEL
# ==========================================

try:

    with st.spinner("Loading AI Model..."):

        model, feature_columns, dataset, targets = train_model()

except Exception as e:

    st.error("Unable to load AI model. Check internet connection.")
    st.exception(e)
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    "<h2 style='color:#40E0D0;'>🩺 Diabetes AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Risk Prediction",
        "Dataset Analytics",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "**Group 8**  \n"
    "Artificial Intelligence Project"
)

st.sidebar.caption(
    "Early Stage Diabetes Risk Prediction"
)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    'Diabetes Risk Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Early Stage Diabetes Risk Assessment Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    total_records = len(dataset)
    positive_cases = int((targets == 1).sum())
    negative_cases = int((targets == 0).sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", total_records)
    col2.metric("Positive Cases", positive_cases)
    col3.metric("Negative Cases", negative_cases)
    col4.metric("AI Algorithm", "Random Forest")

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Dataset Distribution")

        distribution = pd.DataFrame({
            "Cases": [
                positive_cases,
                negative_cases
            ]
        }, index=["Positive", "Negative"])

        st.bar_chart(distribution)

    with right:

        st.subheader("Project Information")

        st.info("""
        **Project:** Early Stage Diabetes Risk Prediction

        **Group:** Group 8

        **Algorithm:** Random Forest Classifier

        **Dataset:** UCI Early Stage Diabetes

        **Framework:** Streamlit

        **Language:** Python
        """)

    st.markdown("---")

    st.subheader("System Features")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 🧠 AI Model")
        st.write("Machine learning based diabetes prediction.")

    with c2:
        st.markdown("### 👤 Patient Input")
        st.write("Enter age, gender and health symptoms.")

    with c3:
        st.markdown("### 📊 Risk Analysis")
        st.write("View model predictions and probability.")


# ==========================================
# RISK PREDICTION PAGE
# ==========================================

elif page == "Risk Prediction":

    st.markdown(
        '<div class="main-title">Patient Risk Assessment</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter patient information to generate an AI prediction."
    )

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

    with st.form("patient_form"):

        st.subheader("Personal Information")

        age = st.number_input(
            "Patient Age",
            min_value=1,
            max_value=100,
            value=30
        )

        st.markdown("---")

        st.subheader("Health Symptoms")

        answers = {}

        col1, col2 = st.columns(2)

        for index, (column, question) in enumerate(
            questions.items()
        ):

            target_col = col1 if index % 2 == 0 else col2

            with target_col:

                if column == "gender":

                    answers[column] = st.selectbox(
                        question,
                        ["Male", "Female"]
                    )

                else:

                    answers[column] = st.selectbox(
                        question,
                        ["No", "Yes"]
                    )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 Predict Diabetes Risk"
        )

    if submitted:

        input_data = {"age": age}

        for column, answer in answers.items():
            input_data[column] = answer

        input_df = pd.DataFrame([input_data])

        input_encoded = pd.get_dummies(
            input_df,
            drop_first=False,
            dtype=int
        )

        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        prediction = model.predict(input_encoded)[0]

        probabilities = model.predict_proba(input_encoded)[0]

        positive_index = list(model.classes_).index(1)

        probability = probabilities[positive_index] * 100

        st.markdown("---")

        st.subheader("Prediction Results")

        if prediction == 1:

            st.error("⚠️ Model Prediction: POSITIVE")

            st.write(
                "The AI model identified a pattern associated "
                "with a positive diabetes result."
            )

        else:

            st.success("✅ Model Prediction: NEGATIVE")

            st.write(
                "The AI model identified a pattern associated "
                "with a negative diabetes result."
            )

        st.metric(
            "Positive Class Model Probability",
            f"{probability:.2f}%"
        )

        st.progress(int(round(probability)))

        st.warning(
            "Educational project only. This result is not a "
            "medical diagnosis or clinically validated risk score. "
            "Consult a healthcare professional for proper testing."
        )


# ==========================================
# DATASET ANALYTICS
# ==========================================

elif page == "Dataset Analytics":

    st.markdown(
        '<div class="main-title">Dataset Analytics</div>',
        unsafe_allow_html=True
    )

    st.write("Explore the dataset used for training the AI model.")

    col1, col2 = st.columns(2)

    col1.metric("Total Records", len(dataset))
    col2.metric("Total Features", len(dataset.columns))

    st.markdown("---")

    st.subheader("Age Distribution")

    st.bar_chart(
        dataset["age"].value_counts().sort_index()
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        dataset.head(20),
        use_container_width=True
    )

    st.subheader("Dataset Statistics")

    st.dataframe(
        dataset.describe(include="all"),
        use_container_width=True
    )

    st.subheader("Feature Importance")

    importance = pd.DataFrame({

        "Feature": feature_columns,
        "Importance": model.feature_importances_

    }).sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    st.bar_chart(
        importance.set_index("Feature")
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About Our Project</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ### Early Stage Diabetes Risk Prediction

    This project uses Artificial Intelligence and
    Machine Learning to identify patterns associated
    with early-stage diabetes.

    ### Machine Learning Algorithm

    Random Forest Classifier.

    ### Technologies Used

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - UCI Machine Learning Repository

    ### Project Group

    **Group Number:** 8

    **Project Type:** Artificial Intelligence

    ### Disclaimer

    This application is developed for academic
    and educational purposes only.
    """)

    st.markdown("---")

    st.success(
        "Developed as an Artificial Intelligence academic project - Group 8."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    color:#40E0D0;
    padding:15px;
    font-size:14px;
">

<b>Diabetes AI Dashboard | Group 8</b>

<br>

Artificial Intelligence Project

<br>

For Educational Purposes Only

</div>
""", unsafe_allow_html=True)
