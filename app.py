from fastapi import FastAPI
from pydantic import BaseModel
from detector import FraudDetector

app = FastAPI()
detector = FraudDetector()

class Transaction(BaseModel):
    transaction_id: int
    merchant_id: int
    user_id: int
    card_number: str
    transaction_date: str
    transaction_amount: float
    device_id: int

@app.post("/fraud_detector")
def predict(transaction: Transaction):
    result = detector.process_transaction(transaction.model_dump())
    return {
        "transaction_id": transaction.transaction_id,
        "recommendation": result
    }
