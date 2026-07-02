import pandas as pd

df = pd.read_csv("data/raw/telco_churn.csv")
print(df.shape)
print(df.head())

print(df.info())
print(df.isnull().sum())

print(df["TotalCharges"].unique()[:20])

converted = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("how many became NaN (failed to convert):", converted.isnull().sum())
print(df[converted.isnull()][["customerID", "tenure", "TotalCharges"]])

# Fix TotalCharges: convert to numeric, which turns the 11 blanks into NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Drop the 11 rows where TotalCharges is now NaN
df = df.dropna(subset=["TotalCharges"])

# Verify: check the new shape and the fixed type
print("shape after dropping:", df.shape)
print("TotalCharges dtype now:", df["TotalCharges"].dtype)

print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True))