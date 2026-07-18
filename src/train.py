import os
import joblib

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score

from preprocessing import load_data
from preprocessing import preprocess_data

df = load_data("data/creditcard.csv")

df = preprocess_data(df)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

prob = model.predict_proba(X_test)[:,1]

print(classification_report(y_test, pred))

print("ROC AUC:", roc_auc_score(y_test, prob))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fraud_model.pkl")

print("Model Saved Successfully")