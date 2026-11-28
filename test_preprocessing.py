import pandas as pd
from preprocessing_data import preprocess

with open('chat.txt', 'r', encoding='utf-8') as f:
    data = f.read()

df = preprocess(data)

print(f"--- DataFrame Shape: {df.shape} ---")
print(f"\n--- Columns ({len(df.columns)}) ---")
print(df.columns.tolist())
print(f"\n--- Data Types ---")
print(df.dtypes)
print(f"\n--- First 5 Rows ---")
print(df.head().to_string())
print(f"\n--- Null Values ---")
print(df.isnull().sum())
print(f"\n--- Unique Users ---")
print(df['user'].unique())
print(f"\n--- User Message Counts ---")
print(df['user'].value_counts())

date_min = df['date'].min()
date_max = df['date'].max()
print(f"\n--- Date Range ---")
print(f"From: {date_min} To: {date_max}")

print(f"\n--- Sample Periods ---")
print(df['period'].value_counts().head(10))

print(f"\n--- Group Notifications ---")
print(f"Group notification rows: {(df['user'] == 'group_notification').sum()}")

print(f"\n--- NaT dates ---")
print(f"NaT dates: {df['date'].isna().sum()}")
