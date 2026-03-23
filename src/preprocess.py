import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_split_data(path):
    df = pd.read_csv(path)

    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    scaler_time = StandardScaler()
    scaler_amount = StandardScaler()

    # Scale Time
    X_train['Time'] = scaler_time.fit_transform(X_train[['Time']])
    X_test['Time'] = scaler_time.transform(X_test[['Time']])

    # Scale Amount
    X_train['Amount'] = scaler_amount.fit_transform(X_train[['Amount']])
    X_test['Amount'] = scaler_amount.transform(X_test[['Amount']])

    return X_train, X_test, scaler_time, scaler_amount