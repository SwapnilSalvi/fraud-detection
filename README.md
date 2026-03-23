# 💳 Credit Card Fraud Detection System

## 📌 Project Overview

This project builds a machine learning model to detect fraudulent credit card transactions using a highly imbalanced real-world dataset. The goal is to accurately identify fraud cases while minimizing false alarms.

---

## 🚀 Key Highlights

* Handled **extreme class imbalance (~0.17% fraud cases)**
* Performed detailed **EDA to identify fraud patterns**
* Built multiple models:

  * Logistic Regression (baseline)
  * Random Forest (final model)
* Applied imbalance handling techniques:

  * Class Weights
  * SMOTE (Synthetic Minority Oversampling)
* Performed **threshold tuning** to optimize precision-recall trade-off
* Deployed using **Streamlit web application**

---

## 📊 Dataset

* **Source:** Kaggle Credit Card Fraud Detection dataset
* **Transactions:** 284,000+
* **Fraud Cases:** ~0.17%
* Features:

  * `Time`, `Amount`
  * `V1–V28` (PCA-transformed anonymized features)
  * `Class` (Target: 0 = Normal, 1 = Fraud)

Dataset is not included in this repository due to size limitations.

Download it from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file in:
data/creditcard.csv

---

## 🔍 Exploratory Data Analysis (EDA)

Key insights:

* Dataset is highly imbalanced
* Fraud transactions are generally of lower amounts
* No missing values present
* Certain features show strong correlation with fraud
* Time-based patterns indicate behavioral anomalies

---

## ⚙️ Machine Learning Pipeline

### 1. Preprocessing

* Stratified train-test split
* Feature scaling (`Time`, `Amount`)
* Maintained class distribution in splits

### 2. Modeling

* Logistic Regression (baseline)
* Random Forest Classifier (final model)

### 3. Imbalance Handling

* Class weights
* SMOTE (oversampling minority class)

### 4. Evaluation Metrics

* Precision
* Recall
* F1-score
* Confusion Matrix

> Accuracy was avoided due to class imbalance.

---

## 🎯 Final Model Performance (Random Forest)

* **Precision:** 96%
* **Recall:** 81%
* **F1-score:** 88%
* **False Positives:** 3
* **Fraud Detected:** 79 / 98

---

## ⚖️ Threshold Tuning

Different thresholds were tested to balance precision and recall:

| Threshold | Precision | Recall |
| --------- | --------- | ------ |
| 0.5       | 0.96      | 0.81 ✅ |
| 0.6       | 0.97      | 0.74   |
| 0.7       | 0.97      | 0.69   |

**Final Choice:** 0.5
→ Best balance between fraud detection and false alarms.

---

## 🌐 Streamlit App Features

* Input transaction details (Time, Amount, V1–V28)
* Predict fraud probability
* Display risk level:

  * 🟢 Low Risk
  * 🟡 Medium Risk
  * 🔴 High Risk

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Imbalanced-learn (SMOTE)
* Streamlit

---

## 📁 Project Structure

```
fraud-detection/
│
├── data/
│   └── creditcard.csv
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── app.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### 1. Clone repository

```
git clone <your-repo-link>
cd fraud-detection
```

### 2. Create virtual environment

```
python3 -m venv frauddetectenv
source frauddetectenv/bin/activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Train model

```
python src/train.py
```

### 5. Run Streamlit app

```
streamlit run app.py
```

---

## 🧠 Key Learnings

* Accuracy is misleading for imbalanced datasets
* Recall is critical in fraud detection
* Precision-recall trade-off must be carefully managed
* Threshold tuning can significantly improve model performance
* Random Forest handles complex fraud patterns better than linear models

---

## 💼 Business Impact

* Detects majority of fraudulent transactions
* Minimizes false alerts for genuine users
* Achieves a strong balance between risk detection and customer experience

---

## 🚀 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* ROC-AUC curve visualization
* Feature importance dashboard
* Deployment on Streamlit Cloud / AWS

---

## 👨‍💻 Author

**Swapnil Salvi**

---

## ⭐ If you found this project useful, give it a star!