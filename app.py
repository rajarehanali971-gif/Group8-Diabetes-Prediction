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
