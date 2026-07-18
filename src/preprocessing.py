import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):

    df = df.copy()

    scaler = StandardScaler()

    df['Amount'] = scaler.fit_transform(df[['Amount']])

    if 'Time' in df.columns:
        df.drop('Time', axis=1, inplace=True)

    return df