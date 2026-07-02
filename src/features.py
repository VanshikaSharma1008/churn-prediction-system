import pandas as pd


def build_features(df):
    """Turn raw columns into model-ready numeric features."""
    df = df.copy()   # work on a copy, never mutate the original

    # 1. Encode the target: Churn Yes->1, No->0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # 2. Drop customerID - it's a unique ID, useless for prediction
    df = df.drop(columns=["customerID"])

    # 3. One-hot encode all remaining text (categorical) columns
    df = pd.get_dummies(df, drop_first=True)

    return df


if __name__ == "__main__":
    from data import load_data
    df = load_data()
    df = build_features(df)
    print("shape after encoding:", df.shape)
    print("all dtypes now numeric?")
    print(df.dtypes.value_counts())