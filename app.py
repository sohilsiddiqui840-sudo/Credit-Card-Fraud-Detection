
import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

# --------------------------------
# 2. DATA PREPROCESSING
# --------------------------------

X = df.drop(columns=["Class"])
y = df["Class"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

# --------------------------------
# 3. TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------
# 4. CREATE ML PIPELINE
# --------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000
    ))
])

# --------------------------------
# 5. TRAIN MODEL
# --------------------------------

model.fit(X_train, y_train)

print("Model training completed!")

# --------------------------------
# 6. PREDICTION
# --------------------------------

y_pred = model.predict(X_test)

# --------------------------------
# 7. MODEL EVALUATION
# --------------------------------

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(
        y_test, y_pred, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, y_pred, zero_division=0
    )),
    "f1": float(f1_score(
        y_test, y_pred, zero_division=0
    )),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).tolist(),
    "report": classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )
}

# --------------------------------
# 8. CREATE MODELS FOLDER
# --------------------------------

os.makedirs("models", exist_ok=True)

# --------------------------------
# 9. SAVE TRAINED MODEL
# --------------------------------

joblib.dump(
    model,
    "models/fraud_model.pkl"
)

# --------------------------------
# 10. SAVE METADATA
# --------------------------------

metadata = {
    "features": X.columns.tolist(),
    "metrics": metrics
}

with open("models/metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

# --------------------------------
# 11. DISPLAY RESULTS
# --------------------------------

print("\nModel and metadata saved successfully!")

print("Accuracy:", metrics["accuracy"])
print("Precision:", metrics["precision"])
print("Recall:", metrics["recall"])
print("F1 Score:", metrics["f1"])
print("Confusion Matrix:", metrics["confusion_matrix"])
