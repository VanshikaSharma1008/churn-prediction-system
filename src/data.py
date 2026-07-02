import pandas as pd


def load_data(path="data/raw/telco_churn.csv"):
    """Load the raw Telco churn data and clean it."""
    df = pd.read_csv(path)

    # Fix TotalCharges: it loads as text because of blank strings.
    # Convert to numeric (blanks become NaN), then drop those rows.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    return df


# quick test: run this file directly to check it works
if __name__ == "__main__":
    df = load_data()
    print("loaded and cleaned:", df.shape)
    print("TotalCharges dtype:", df["TotalCharges"].dtype)