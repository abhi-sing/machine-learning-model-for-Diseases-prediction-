"""
disease_prediction.py
Example: train a disease-prediction classifier using sklearn's breast cancer dataset.
Produces:
 - printed evaluation metrics
 - saves model to `model.joblib`
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import joblib
import matplotlib.pyplot as plt

def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)  # 0 = malignant, 1 = benign (sklearn's encoding)
    return X, y, data

def preprocess(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def train_model(X, y):
    # 1) split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) preprocess (scaling)
    X_train_scaled, X_test_scaled, scaler = preprocess(X_train, X_test)

    # 3) model
    clf = RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced"
    )
    clf.fit(X_train_scaled, y_train)

    # 4) cross-validated score (on training)
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5, scoring="roc_auc")
    print(f"Cross-validated ROC AUC (train): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 5) evaluate on test
    y_pred = clf.predict(X_test_scaled)
    y_proba = clf.predict_proba(X_test_scaled)[:, 1]  # probability for positive class

    print("Test Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("ROC AUC (test):", roc_auc_score(y_test, y_proba))

    # plot ROC curve (optional)
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (test)")
    plt.grid(True)
    plt.show()

    return {
        "model": clf,
        "scaler": scaler,
        "X_test": X_test,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
    }

def save_pipeline(model, scaler, path_model="model.joblib", path_scaler="scaler.joblib"):
    joblib.dump(model, path_model)
    joblib.dump(scaler, path_scaler)
    print(f"Saved model -> {path_model} and scaler -> {path_scaler}")

def load_pipeline(path_model="model.joblib", path_scaler="scaler.joblib"):
    model = joblib.load(path_model)
    scaler = joblib.load(path_scaler)
    return model, scaler

def predict_sample(model, scaler, sample_df):
    """
    sample_df: pd.DataFrame with same columns as training features (single row or many rows)
    returns: predicted labels and probabilities
    """
    X_scaled = scaler.transform(sample_df)
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1]
    return preds, probs

if __name__ == "__main__":
    # load
    X, y, raw = load_data()
    print("Dataset:", raw.DESCR.splitlines()[0])

    # train + eval
    res = train_model(X, y)

    # save
    save_pipeline(res["model"], res["scaler"])

    # --- Example: reload and predict a single sample from the test set ---
    model_loaded, scaler_loaded = load_pipeline()
    sample = res["X_test"].iloc[[0]]  # single sample as DataFrame
    pred_label, pred_prob = predict_sample(model_loaded, scaler_loaded, sample)
    label_name = raw.target_names  # e.g. ['malignant' 'benign']
    print("\nExample single-sample prediction:")
    print("Predicted label (0/1):", pred_label[0], " ->", label_name[pred_label[0]])
    print("Predicted probability (positive class index 1):", pred_prob[0])
