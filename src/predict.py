import joblib
import pandas as pd

model = joblib.load("models/fraud_model.pkl")

def predict_transaction(features):

    df = pd.DataFrame([features])

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    return prediction, probability