from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

from data import load_data
from features import build_features


def train_model():
    # 1. Load clean data, build features
    df = load_data()
    df = build_features(df)

    # 2. Split into X (inputs) and y (target)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # 3. Train/test split - 80% train, 20% test, stratified to keep
    #    the churn ratio balanced in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features: fit the scaler on training data ONLY, then apply to both
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 4. Train a baseline model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 5. Evaluate honestly on the unseen test set
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    return model


if __name__ == "__main__":
    train_model()