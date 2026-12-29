import pandas as pd

# Load Dataset
df = pd.read_csv("data/creditcard.csv")

# Check Missing Values
print("\n========== MISSING VALUES ==========")

# ========== FEATURES AND TARGET SEPARATION ==========

X = df.drop("Class", axis=1)
y = df["Class"]

print("\n========== FEATURES AND TARGET ==========")

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nTarget Distribution:")
print(y.value_counts())

print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

from sklearn.model_selection import train_test_split

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")

print("X Train:", X_train.shape)
print("X Test:", X_test.shape)
print("Y Train:", y_train.shape)
print("Y Test:", y_test.shape)

# ========== FEATURE SCALING ==========

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train["Amount"] = scaler.fit_transform(
    X_train[["Amount"]]
)

X_test["Amount"] = scaler.transform(
    X_test[["Amount"]]
)

X_train["Time"] = scaler.fit_transform(
    X_train[["Time"]]
)

X_test["Time"] = scaler.transform(
    X_test[["Time"]]
)

print("\n========== FEATURE SCALING ==========")

print(X_train[["Time", "Amount"]].head())

print("\nScaling Completed Successfully!")