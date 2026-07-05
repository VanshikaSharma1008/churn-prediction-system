from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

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

    # Baseline: logistic regression (linear boundary)
    print("=== Logistic Regression (baseline) ===")
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train, y_train)
    print(classification_report(y_test, lr.predict(X_test)))

    # Random Forest (non-linear boundary)
    print("=== Random Forest ===")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    print(classification_report(y_test, rf.predict(X_test)))

    # Save the model + scaler so we can serve them later
    joblib.dump(lr, "models/churn_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Saved model and scaler to models/")

    return lr



if __name__ == "__main__":
    train_model()