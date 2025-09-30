import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

FEATURES = [
    "transaction_amount",
    "hour",
    "day_of_week",
    "device_id",
    "unique_cards",
    "unique_devices",
    "transaction_per_day"
]

def train_model():
    sample = pd.read_csv("transactional-sample.csv")

    # Feature engineering
    sample["transaction_date"] = pd.to_datetime(sample["transaction_date"])
    sample["hour"] = sample["transaction_date"].dt.hour
    sample["day_of_week"] = sample["transaction_date"].dt.dayofweek
    sample['unique_cards'] = sample.groupby("device_id")["card_number"].transform("nunique")
    sample['unique_devices'] = sample.groupby("user_id")["device_id"].transform("nunique")
    sample['transaction_per_day'] = sample.groupby("user_id")["transaction_id"].transform("nunique")

    X = sample[FEATURES]
    y = sample["has_cbk"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=500, random_state=42))
    ])

    model.fit(X_train, y_train)
    joblib.dump(model, "model.pkl")

def load_model():
    return joblib.load("model.pkl")

def check_transaction(transaction: dict):
    model = load_model()
    tx_df = pd.DataFrame([transaction])
    return model.predict_proba(tx_df)[:, 1] > 0.6