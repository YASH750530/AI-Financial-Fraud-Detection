
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Create output folder
os.makedirs("outputs", exist_ok=True)

print("\n========== DATASET ANALYSIS ==========")

# 1. Basic information
print("\nTotal Transactions:", len(df))
print("Total Fraud:", (df["Class"] == 1).sum())
print("Total Genuine:", (df["Class"] == 0).sum())

# 2. Fraud percentage
fraud_percentage = df["Class"].mean() * 100

print("\nFraud Percentage:", round(fraud_percentage, 4), "%")
print("Genuine Percentage:", round(100 - fraud_percentage, 4), "%")

# 3. Transaction amount analysis
print("\nTransaction Amount Statistics:")
print(df.groupby("Class")["Amount"].describe())

# 4. Top features correlated with fraud
correlations = df.corr(numeric_only=True)["Class"]
correlations = correlations.drop("Class")
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print("\nTop 10 Features Related to Fraud:")
print(correlations.head(10))

sns.set_theme(style="whitegrid")

# Graph 1: Fraud vs Genuine
plt.figure(figsize=(8, 5))

counts = df["Class"].value_counts().sort_index()

sns.barplot(
    x=["Genuine", "Fraud"],
    y=[counts[0], counts[1]]
)

plt.title("Genuine vs Fraud Transactions")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("outputs/fraud_distribution.png")
plt.show()

# Graph 2: Fraud percentage
plt.figure(figsize=(7, 7))

plt.pie(
    [counts[0], counts[1]],
    labels=["Genuine", "Fraud"],
    autopct="%1.3f%%",
    startangle=90
)

plt.title("Transaction Class Distribution")
plt.tight_layout()
plt.savefig("outputs/fraud_percentage.png")
plt.show()

# Graph 3: Transaction amount
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount"
)

plt.yscale("symlog")
plt.xticks([0, 1], ["Genuine", "Fraud"])
plt.title("Transaction Amount Distribution")
plt.tight_layout()
plt.savefig("outputs/amount_analysis.png")
plt.show()

# Graph 4: Top feature correlations
top_features = correlations.head(10).index.tolist()
top_features.append("Class")

plt.figure(figsize=(11, 8))

sns.heatmap(
    df[top_features].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Top Features Correlated With Fraud")
plt.tight_layout()
plt.savefig("outputs/feature_correlation.png")
plt.show()

print("\nAll analysis completed successfully!")
print("Graphs saved inside outputs folder.")
