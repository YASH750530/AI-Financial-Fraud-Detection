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



# ========== SAVE MODEL PERFORMANCE GRAPHS ==========

import matplotlib.pyplot as plt
import numpy as np

os.makedirs("outputs", exist_ok=True)

# Calculate Accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

# Graph 1: Model Comparison
plt.figure(figsize=(8, 5))

models = ["Logistic Regression", "Random Forest"]
accuracies = [lr_accuracy * 100, rf_accuracy * 100]

bars = plt.bar(models, accuracies)

plt.title("Machine Learning Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(99, 100)

for bar, value in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.4f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=300)
plt.close()

# Graph 2: Random Forest Confusion Matrix
cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(7, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("Random Forest Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["Genuine", "Fraud"])
plt.yticks([0, 1], ["Genuine", "Fraud"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

print("\nPerformance graphs saved successfully!")
