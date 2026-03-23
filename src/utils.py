import numpy as np


def predict_fraud(model, scaler_time, scaler_amount, input_data, threshold=0.5):
    input_array = np.array(input_data).reshape(1, -1)

    # Scale Time
    input_array[0][0] = scaler_time.transform([[input_array[0][0]]])[0][0]

    # Scale Amount
    input_array[0][-1] = scaler_amount.transform([[input_array[0][-1]]])[0][0]

    prob = model.predict_proba(input_array)[0][1]
    prediction = int(prob > threshold)

    return prediction, prob


def get_risk_level(prob):
    if prob < 0.3:
        return "Low Risk 🟢"
    elif prob < 0.7:
        return "Medium Risk 🟡"
    else:
        return "High Risk 🔴"