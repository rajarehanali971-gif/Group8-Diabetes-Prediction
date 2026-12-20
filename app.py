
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
# PROFESSIONAL CSS THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1724;
    color: #EAF2F8;
}

[data-testid="stSidebar"] {
    background-color: #14283A;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #42D6C3;
}

.subtitle {
    color: #A9BBC9;
    font-size: 15px;
}

.metric-card {
    background: #14283A;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #25445B;
}

.metric-title {
    color: #A9BBC9;
    font-size: 14px;
}

.metric-value {
    color: #42D6C3;
    font-size: 27px;
    font-weight: bold;
}

.section-title {
    color: #42D6C3;
    font-size: 23px;
    font-weight: 700;
}

div.stButton > button {
    background-color: #18B7A0;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 22px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #119681;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #14283A;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #25445B;
}

h1, h2, h3 {
    color: #40E0D0;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD AND TRAIN AI MODEL
# ==========================================

@st.cache_resource
def train_model():

    data = fetch_ucirepo(id=529)

    X = data.data.features.copy()
    y = data.data.targets.iloc[:, 0].copy()

    # Clean column names
    X.columns = (
        X.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    # Clean target values
    y = y.astype(str).str.strip().str.lower()

    y = y.map({
        "positive": 1,
        "negative": 0
    })

    # Convert age into numeric
    X["age"] = pd.to_numeric(
        X["age"], errors="coerce"
    )

    # Remove invalid target records
    valid = y.notna()

    X = X.loc[valid].copy()
    y = y.loc[valid].astype(int)

    # Fill missing age values
    X["age"] = X["age"].fillna(
        X["age"].median()
    )

    # Fill missing categorical values
    for col in X.columns:

        if col != "age":
            X[col] = (
                X[col]
                .fillna(X[col].mode().iloc[0])
                .astype(str)
                .str.strip()
            )

    # Encode categorical features
    X_encoded = pd.get_dummies(
        X,
        drop_first=False,
        dtype=int
    )

    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_encoded, y)

    return (
        model,
        X_encoded.columns.tolist(),
        X,
        y
    )

# ==========================================
# MODEL INITIALIZATION
# ==========================================

try:

    with st.spinner("Loading AI model..."):

        model, feature_columns, dataset, targets = train_model()

except Exception as e:

    st.error(
        "Unable to load the AI model. "
        "Please check your internet connection "
        "and installed requirements."
    )

    st.exception(e)
    st.stop()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    "<h2 style='color:#42D6C3;'>🩺 Diabetes AI</h2>",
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
    '<div class="main-title">Diabetes Risk Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered early-stage diabetes risk assessment dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    total_records = len(dataset)

    positive_cases = int((targets == 1).sum())

    negative_cases = int((targets == 0).sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        total_records
    )

    col2.metric(
        "Positive Cases",
        positive_cases
    )

    col3.metric(
        "Negative Cases",
        negative_cases
    )

    col4.metric(
        "AI Algorithm",
        "Random Forest"
    )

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

        st.info(
            """
            **Project:** Early Stage Diabetes Risk Prediction

            **Group:** Group 8

            **Algorithm:** Random Forest Classifier

            **Dataset:** UCI Early Stage Diabetes Risk Prediction

            **Framework:** Streamlit

            **Language:** Python
            """
        )

    st.markdown("---")

    st.subheader("System Features")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 🧠 AI Model")
        st.write(
            "Machine learning model trained "
            "to identify diabetes-related patterns."
        )

    with c2:
        st.markdown("### 👤 Patient Input")
        st.write(
            "Enter patient age, gender and "
            "health-related symptoms."
        )

    with c3:
        st.markdown("### 📊 Risk Analysis")
        st.write(
            "View the predicted class and "
            "model probability."
        )

# ==========================================
# RISK PREDICTION PAGE
# ==========================================

elif page == "Risk Prediction":

    st.markdown(
        '<div class="section-title">Patient Risk Assessment</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the following information to "
        "generate an AI prediction."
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

        # Match training preprocessing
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

        probabilities = model.predict_proba(
            input_encoded
        )[0]

        positive_index = list(model.classes_).index(1)

        probability = probabilities[positive_index] * 100

        st.markdown("---")

        st.subheader("Prediction Results")

        if prediction == 1:

            st.error(
                "⚠️ Model Prediction: POSITIVE"
            )

            st.write(
                "The AI model identified a pattern "
                "associated with a positive diabetes result."
            )

        else:

            st.success(
                "✅ Model Prediction: NEGATIVE"
            )

            st.write(
                "The AI model identified a pattern "
                "associated with a negative diabetes result."
            )

        st.metric(
            "Model Probability for Positive Class",
            f"{probability:.2f}%"
        )

        st.progress(
            int(round(probability))
        )

        st.warning(
            "Educational project only. This AI prediction "
            "is not a medical diagnosis. Model probability "
            "is not a clinically validated risk score. "
            "Consult a qualified healthcare professional "
            "for proper testing and diagnosis."
        )

# ==========================================
# DATASET ANALYTICS PAGE
# ==========================================

elif page == "Dataset Analytics":

    st.markdown(
        '<div class="section-title">Dataset Analytics</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the dataset used for training "
        "the machine learning model."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Dataset Records",
            len(dataset)
        )

    with col2:

        st.metric(
            "Total Features",
            len(dataset.columns)
        )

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
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">About Our Project</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        ### Early Stage Diabetes Risk Prediction

        This project uses Artificial Intelligence and
        Machine Learning to identify patterns associated
        with early-stage diabetes.

        ### Machine Learning Algorithm

        Random Forest Classifier is used to analyze
        patient information and generate predictions.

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

        It must not be used as a replacement for
        professional medical testing or diagnosis.
        """
    )

    st.markdown("---")

    st.success(
        "Developed as an Artificial Intelligence "
        "academic project - Group 8."
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#91A6B6; padding:10px;">

    Diabetes AI Dashboard | Group 8

    <br>

    Artificial Intelligence Project

    <br>

    For Educational Purposes Only

    </div>
    """,
    unsafe_allow_html=True
)
