import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Load data

df = pd.read_csv(
    "data/processed/churn_processed.csv"
)

target_col = "Churn_Yes"

X = df.drop(target_col, axis=1)
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load models

lr = joblib.load(
    "models/logistic_regression.pkl"
)

rf = joblib.load(
    "models/random_forest.pkl"
)

models = {
    "Logistic Regression": lr,
    "Random Forest": rf
}

with open(
    "reports/metrics.txt",
    "w"
) as file:

    for name, model in models.items():

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions
        )

        recall = recall_score(
            y_test,
            predictions
        )

        f1 = f1_score(
            y_test,
            predictions
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        report = classification_report(
            y_test,
            predictions
        )

        cm = confusion_matrix(
            y_test,
            predictions
        )

        result = f"""
================================
{name}
================================

Accuracy: {accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
ROC-AUC: {roc_auc:.4f}

Confusion Matrix:
{cm}

Classification Report:
{report}

"""

        print(result)

        file.write(result)

print("Evaluation completed.")