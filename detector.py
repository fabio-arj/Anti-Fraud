import pandas as pd
from datetime import datetime, timedelta
from ml_model import check_transaction, train_model, FEATURES

class FraudDetector:
    def __init__(self):
        self.transactions = []
        self._seed_transactions("transactional-sample.csv")
        self.chargeback_users = set()
        train_model()  # ensure model is trained on startup

    def add_chargeback(self, user_id: int):
        self.chargeback_users.add(user_id)   
        
    def _seed_transactions(self, seed_file):
        """
        Load historical/sample transactions to populate self.transactions for realistic features.
        """
        df = pd.read_csv(seed_file)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        for _, row in df.iterrows():
            self.transactions.append({
                "user_id": row["user_id"],
                "device_id": row["device_id"],
                "card_number": row["card_number"],
                "ts": row["transaction_date"]
            })

    def process_transaction(self, tx):
        user_id = tx["user_id"]
        device_id = tx["device_id"]
        amount = tx["transaction_amount"]
        ts = datetime.fromisoformat(tx["transaction_date"])

        # Rule 1: User had previous chargeback
        if user_id in self.chargeback_users:
            return "reject"

        # Rule 2: High amount
        if amount > 1000:
            self.add_chargeback(user_id)
            return "reject"

        # Rule 3: More than 3 tx in 1 minute per user
        recent_tx = [t for t in self.transactions if t["user_id"] == user_id and (ts - t["ts"]) < timedelta(minutes=1)]
        if len(recent_tx) >= 3:
            self.add_chargeback(user_id)
            return "reject"

        # Rule 4: Too many cards per device
        device_cards = {t["card_number"] for t in self.transactions if t["device_id"] == device_id and (ts - t["ts"]) < timedelta(minutes=5)}
        if len(device_cards) > 5:
            self.add_chargeback(user_id)
            return "reject"

        # Rule 5: Too many devices per user
        user_devices = {t["device_id"] for t in self.transactions if t["user_id"] == user_id and (ts - t["ts"]) < timedelta(minutes=5)}
        if len(user_devices) > 3:
            self.add_chargeback(user_id)
            return "reject"
          
        # --- Compute aggregated features ---
        past_tx = [t for t in self.transactions if t["ts"] <= ts]

        unique_cards = len({t["card_number"] for t in past_tx if t["device_id"] == device_id})
        unique_devices = len({t["device_id"] for t in past_tx if t["user_id"] == user_id})
        transaction_per_day = len([t for t in past_tx if t["user_id"] == user_id and t["ts"].date() == ts.date()])

        tx_features = {
            "transaction_amount": tx["transaction_amount"],
            "hour": ts.hour,
            "day_of_week": ts.weekday(),
            "device_id": device_id,
            "unique_cards": unique_cards,
            "unique_devices": unique_devices,
            "transaction_per_day": transaction_per_day,
        }

        recommendation = "reject" if check_transaction(tx_features) else "approve"
        
        if recommendation == "reject": self.add_chargeback(user_id)

        self.transactions.append({
            "user_id": user_id,
            "device_id": device_id,
            "card_number": tx["card_number"],
            "ts": ts
        })

        return recommendation
