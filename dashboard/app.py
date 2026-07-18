import streamlit as st
import pandas as pd
import joblib
import os
import sqlite3
import plotly.express as px
import shap

# ---------------------------------
# Page Config
# ---------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------
# Load Model
# ---------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "fraud_model.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "creditcard.csv"
)

model = joblib.load(MODEL_PATH)

# ---------------------------------
# Database
# ---------------------------------
conn = sqlite3.connect(
    "transactions.db",
    check_same_thread=False
)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS transactions(
id INTEGER PRIMARY KEY AUTOINCREMENT,
probability REAL,
prediction INTEGER
)
""")

conn.commit()

# ---------------------------------
# Sidebar
# ---------------------------------
st.sidebar.title("💳 Fraud Detection")

page = st.sidebar.selectbox(
    "Navigation",
    [
        "🏠 Dashboard",
        "⚠ Fraud Detection",
        "📈 Analytics",
        "📊 Reports"
    ]
)

# ---------------------------------
# DASHBOARD PAGE
# ---------------------------------
if page == "🏠 Dashboard":

    st.title("💳 Credit Card Fraud Detection")

    df = pd.read_csv(DATA_PATH)

    total_transactions = len(df)

    frauds = df["Class"].sum()

    fraud_percent = round(
        (frauds / total_transactions) * 100,
        2
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Transactions",
        total_transactions
    )

    c2.metric(
        "Fraud Cases",
        frauds
    )

    c3.metric(
        "Fraud %",
        fraud_percent
    )

    st.success(
        "XGBoost Fraud Detection Model Ready"
    )

# ---------------------------------
# FRAUD DETECTION PAGE
# ---------------------------------
elif page == "⚠ Fraud Detection":

    st.title("⚠ Fraud Detection")

    col1, col2 = st.columns(2)

    features = []

    for i in range(1, 15):
        with col1:
            features.append(
                st.number_input(
                    f"V{i}",
                    value=0.0
                )
            )

    for i in range(15, 29):
        with col2:
            features.append(
                st.number_input(
                    f"V{i}",
                    value=0.0
                )
            )

    amount = st.number_input(
        "Amount",
        min_value=0.0,
        value=0.0
    )

    if st.button("Predict Fraud"):

        columns = [
            "V1","V2","V3","V4","V5","V6","V7",
            "V8","V9","V10","V11","V12","V13",
            "V14","V15","V16","V17","V18",
            "V19","V20","V21","V22","V23",
            "V24","V25","V26","V27","V28",
            "Amount"
        ]

        row = features + [amount]

        data = pd.DataFrame(
            [row],
            columns=columns
        )

        prediction = model.predict(data)[0]

        probability = model.predict_proba(data)[0][1]

        risk_score = probability * 100

        cursor.execute(
            """
            INSERT INTO transactions
            (probability,prediction)
            VALUES (?,?)
            """,
            (
                float(probability),
                int(prediction)
            )
        )

        conn.commit()

        if risk_score < 30:
            level = "LOW"
        elif risk_score < 70:
            level = "MEDIUM"
        else:
            level = "HIGH"

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Fraud Probability",
            f"{risk_score:.2f}%"
        )

        c2.metric(
            "Risk Level",
            level
        )

        c3.metric(
            "Prediction",
            "Fraud" if prediction == 1 else "Legitimate"
        )

        if prediction == 1:
            st.error(
                "Fraudulent Transaction Detected"
            )
        else:
            st.success(
                "Legitimate Transaction"
            )

        # SHAP
        st.subheader(
            "Explainable AI"
        )

        explainer = shap.TreeExplainer(
            model
        )

        shap_values = explainer.shap_values(
            data
        )

        importance = pd.DataFrame({
            "Feature": data.columns,
            "Impact": shap_values[0]
        })

        importance = importance.sort_values(
            by="Impact",
            ascending=False
        )

        st.dataframe(
            importance.head(10)
        )

# ---------------------------------
# ANALYTICS PAGE
# ---------------------------------
elif page == "📈 Analytics":

    st.title(
        "Fraud Analytics"
    )

    df = pd.read_csv(DATA_PATH)

    frauds = df["Class"].sum()

    normal = len(df) - frauds

    fig = px.pie(
        values=[frauds, normal],
        names=["Fraud", "Normal"],
        title="Fraud Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig2 = px.histogram(
        df,
        x="Amount",
        color="Class",
        title="Transaction Amount Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

# ---------------------------------
# REPORT PAGE
# ---------------------------------
elif page == "📊 Reports":

    st.title(
        "Prediction History"
    )

    history = pd.read_sql_query(
        "SELECT * FROM transactions",
        conn
    )

    st.dataframe(
        history
    )

    st.download_button(
        "Download CSV",
        history.to_csv(index=False),
        "prediction_history.csv",
        "text/csv"
    )