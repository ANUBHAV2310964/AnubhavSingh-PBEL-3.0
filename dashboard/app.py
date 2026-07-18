import streamlit as st
import pandas as pd
import joblib
import os
import sqlite3
import plotly.express as px

# ---------------------------------
# Page Config
# ---------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------
# Paths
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

# ---------------------------------
# Load Model
# ---------------------------------
model = joblib.load(MODEL_PATH)

# ---------------------------------
# Database
# ---------------------------------
DB_PATH = os.path.join(
    BASE_DIR,
    "transactions.db"
)

conn = sqlite3.connect(
    DB_PATH,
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
st.sidebar.title("💳 Fraud Detection System")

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

    st.title("💳 Credit Card Fraud Detection System")

    try:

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

    except:

        st.warning(
            "Dataset not available."
        )

    st.success(
        "XGBoost Fraud Detection Model Ready"
    )

# ---------------------------------
# FRAUD DETECTION PAGE
# ---------------------------------
elif page == "⚠ Fraud Detection":

    st.title("⚠ Credit Card Fraud Detection")

    required_columns = [
        "V1","V2","V3","V4","V5","V6","V7",
        "V8","V9","V10","V11","V12","V13",
        "V14","V15","V16","V17","V18",
        "V19","V20","V21","V22","V23",
        "V24","V25","V26","V27","V28",
        "Amount"
    ]

    st.download_button(
        "📥 Download Sample Template",
        pd.DataFrame(
            columns=required_columns
        ).to_csv(index=False),
        file_name="sample_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file:

        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Transactions")

        st.dataframe(data.head())

        missing = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing:

            st.error(
                f"Missing Columns: {missing}"
            )

        else:

            predictions = model.predict(data)

            probabilities = model.predict_proba(data)[:, 1]

            data["Prediction"] = predictions

            data["Fraud Probability"] = (
                probabilities * 100
            ).round(2)

            data["Risk Level"] = data[
                "Fraud Probability"
            ].apply(
                lambda x:
                "LOW" if x < 30
                else "MEDIUM" if x < 70
                else "HIGH"
            )

            # Save History
            for prob, pred in zip(
                probabilities,
                predictions
            ):

                cursor.execute(
                    """
                    INSERT INTO transactions
                    (probability,prediction)
                    VALUES (?,?)
                    """,
                    (
                        float(prob),
                        int(pred)
                    )
                )

            conn.commit()

            st.subheader(
                "Prediction Results"
            )

            st.dataframe(data)

            fraud_count = (
                data["Prediction"] == 1
            ).sum()

            total = len(data)

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Transactions",
                total
            )

            c2.metric(
                "Fraud Detected",
                fraud_count
            )

            c3.metric(
                "Fraud %",
                round(
                    fraud_count / total * 100,
                    2
                )
            )

            st.download_button(
                "📥 Download Results",
                data.to_csv(index=False),
                file_name="fraud_results.csv",
                mime="text/csv"
            )

# ---------------------------------
# ANALYTICS PAGE
# ---------------------------------
elif page == "📈 Analytics":

    st.title("📈 Fraud Analytics")

    try:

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

    except:

        st.warning(
            "Dataset not available."
        )

# ---------------------------------
# REPORTS PAGE
# ---------------------------------
elif page == "📊 Reports":

    st.title("📊 Prediction History")

    history = pd.read_sql_query(
        "SELECT * FROM transactions",
        conn
    )

    st.dataframe(history)

    st.download_button(
        "📥 Download History",
        history.to_csv(index=False),
        file_name="prediction_history.csv",
        mime="text/csv"
    )