import pandas as pd
import joblib

rf = joblib.load(
    "models/random_forest.pkl"
)

df = pd.read_csv(
    "data/processed/churn_processed.csv"
)

X = df.drop(
    "Churn_Yes",
    axis=1
)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print(
    importance.head(15)
)

print(
    "Feature importance saved."
)