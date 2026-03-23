from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(y_test, y_pred):
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


def evaluate_with_threshold(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob > threshold).astype(int)

    print(f"\nEvaluation at threshold = {threshold}")
    evaluate_model(y_test, y_pred)