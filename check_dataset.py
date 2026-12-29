import pandas as pd
import os

file_path = "data/creditcard.csv"

if not os.path.exists(file_path):
    print("ERROR: Dataset file not found!")
else:
    df = pd.read_csv(file_path)

    print("\nDATASET LOADED SUCCESSFULLY!")
    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Transactions:")
    print(df.head())

    print("\nFraud Distribution:")
    print(df["Class"].value_counts())

    print("\nMissing Values:")
    print(df.isnull().sum().sum())

    print("\nDataset Information:")
    print(df.info())