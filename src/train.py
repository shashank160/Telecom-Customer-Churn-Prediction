import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# 1. Load Data
df = pd.read_csv(r"E:\shashank\project\mp\New folder\customer-churn\customer-churn-prediction\data\processed\churn_processed.csv")

# 2. Prepare Features and Target
target_col = "Churn_Yes"
X = df.drop(target_col, axis=1)
y = df[target_col]

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scale Data (Crucial to fix convergence errors)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test) # You'll need this for your evaluation.py later

# 5. Train Models
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_scaled, y_train)

# 6. Save Models and Scaler
os.makedirs("models", exist_ok=True)
joblib.dump(lr, "models/logistic_regression.pkl")
joblib.dump(rf, "models/random_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl") # Important: Save the scaler!

print("Models and scaler trained and saved successfully.")