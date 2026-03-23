import pickle
import os
from sklearn.ensemble import RandomForestClassifier

from preprocess import load_and_split_data, scale_features
from evaluate import evaluate_model

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data path
data_path = os.path.join(BASE_DIR, 'data', 'creditcard.csv')

# Load data
X_train, X_test, y_train, y_test = load_and_split_data(data_path)

# Preprocess
X_train, X_test, scaler_time, scaler_amount = scale_features(X_train, X_test)

# Train model
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# Evaluate
y_pred = rf.predict(X_test)
evaluate_model(y_test, y_pred)

# Save paths
model_path = os.path.join(BASE_DIR, 'model.pkl')
scaler_time_path = os.path.join(BASE_DIR, 'scaler_time.pkl')
scaler_amount_path = os.path.join(BASE_DIR, 'scaler_amount.pkl')

# Save model
with open(model_path, 'wb') as f:
    pickle.dump(rf, f)

with open(scaler_time_path, 'wb') as f:
    pickle.dump(scaler_time, f)

with open(scaler_amount_path, 'wb') as f:
    pickle.dump(scaler_amount, f)

print("Model and scalers saved successfully!")