# models/model.py
import os, pickle, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, SCALER_PATH, TRAIN_SPLIT


def train_model(X, y, verbose=True):
    split_idx = int(len(X) * TRAIN_SPLIT)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_te_sc  = scaler.transform(X_test)

    model = LogisticRegression(C=0.1, max_iter=1000,
                               class_weight="balanced", random_state=42)
    model.fit(X_tr_sc, y_train)
    y_pred = model.predict(X_te_sc)
    y_prob = model.predict_proba(X_te_sc)[:, 1]

    tscv = TimeSeriesSplit(n_splits=5)
    X_sc_all = scaler.transform(X)
    cv_aucs  = []
    for tr, te in tscv.split(X_sc_all):
        m = LogisticRegression(C=0.1, max_iter=1000,
                               class_weight="balanced", random_state=42)
        m.fit(X_sc_all[tr], y.iloc[tr])
        cv_aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X_sc_all[te])[:, 1]))

    metrics = {
        "accuracy":    round(accuracy_score(y_test, y_pred), 4),
        "roc_auc":     round(roc_auc_score(y_test, y_prob), 4),
        "cv_auc_mean": round(np.mean(cv_aucs), 4),
        "cv_auc_std":  round(np.std(cv_aucs), 4),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "report":   classification_report(y_test, y_pred, target_names=["DOWN", "UP"]),
        "confusion": confusion_matrix(y_test, y_pred).tolist(),
    }
    return model, scaler, metrics