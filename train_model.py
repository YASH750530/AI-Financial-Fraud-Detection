import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("data/creditcard.csv")

# Features and Target
X = df.drop("Class", axis=1)
y = df["Class"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature Scaling
scaler = StandardScaler()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)
# ========== LOGISTIC REGRESSION ==========

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create Model
lr_model = LogisticRegression(max_iter=1000)

# Train Model
lr_model.fit(X_train, y_train)

# Prediction
lr_predictions = lr_model.predict(X_test)

# Evaluation
print("\n========== LOGISTIC REGRESSION RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, lr_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_predictions))

print("\nClassification Report:")
print(classification_report(y_test, lr_predictions))

# ========== RANDOM FOREST ==========

from sklearn.ensemble import RandomForestClassifier

# Create Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train Model
print("\nTraining Random Forest Model...")

rf_model.fit(X_train, y_train)

# Prediction
rf_predictions = rf_model.predict(X_test)

# Evaluation
print("\n========== RANDOM FOREST RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, rf_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

# ========== SAVE BEST MODEL ==========

import joblib
import os

os.makedirs("outputs", exist_ok=True)

joblib.dump(rf_model, "outputs/fraud_model.pkl")

joblib.dump(scaler, "outputs/scaler.pkl")

print("\nRandom Forest Model Saved Successfully!")
print("Model: outputs/fraud_model.pkl")
print("Scaler: outputs/scaler.pkl")