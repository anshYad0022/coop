"""
pipeline/walk_forward.py — CUPRUM v6
======================================
Expanding-window walk-forward backtester and production trainer.

WHY THIS EXISTS
---------------
The old _train() used a static 80/20 chronological split. That means:
  - The model trains once on 2014–2022 data
  - It's evaluated on 2022–2025 data (a fundamentally different macro regime)
  - AUC of 0.40 = the model learned signals that *inverted* in the test period

Walk-forward fixes this by:
  1. Training on all data up to time T
  2. Evaluating only on the NEXT refit_every days
  3. Rolling forward and repeating
  4. Stitching all out-of-sample predictions for a realistic AUC

The production model is then trained on ALL available data (no holdout),
with the walk-forward AUC as the honest performance estimate.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler


# ── WALK-FORWARD BACKTEST ──────────────────────────────────────────

def walk_forward_backtest(
    X: pd.DataFrame,
    y: pd.Series,
    min_train_days: int = 500,   # ~2 years minimum before first prediction
    refit_every: int = 63,       # refit quarterly (~63 trading days)
    model_kwargs: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Expanding-window walk-forward backtest.

    Each step:
      1. Train on all data from t=0 to t=train_end
      2. Predict on the next refit_every days (never-seen data)
      3. Advance train_end by refit_every and repeat

    Returns:
      {
        "walk_forward_auc":  float,   # honest out-of-sample AUC
        "walk_forward_acc":  float,   # out-of-sample accuracy
        "walk_forward_logloss": float,
        "n_windows":         int,
        "windows":           list of per-window metrics,
        "all_probs":         list,    # for calibration plots
        "all_labels":        list,
      }
    """
    if model_kwargs is None:
        model_kwargs = dict(C=0.1, max_iter=1000,
                            class_weight="balanced", random_state=42)

    n = len(X)
    all_probs: List[float] = []
    all_labels: List[int] = []
    windows: List[Dict[str, Any]] = []

    for train_end in range(min_train_days, n - refit_every + 1, refit_every):
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test  = X.iloc[train_end: train_end + refit_every]
        y_test  = y.iloc[train_end: train_end + refit_every]

        # Skip windows with too few samples or single class
        if len(X_test) < 5:
            continue
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            continue

        scaler = StandardScaler()
        model  = LogisticRegression(**model_kwargs)
        model.fit(scaler.fit_transform(X_train), y_train)

        probs  = model.predict_proba(scaler.transform(X_test))[:, 1]
        preds  = (probs >= 0.5).astype(int)
        window_auc = roc_auc_score(y_test, probs)

        all_probs.extend(probs.tolist())
        all_labels.extend(y_test.values.tolist())

        windows.append({
            "train_end_date":  str(X.index[train_end - 1].date()),
            "test_start_date": str(X.index[train_end].date()),
            "test_end_date":   str(X.index[min(train_end + refit_every - 1, n - 1)].date()),
            "n_train":         train_end,
            "n_test":          len(X_test),
            "auc":             round(window_auc, 4),
            "accuracy":        round(accuracy_score(y_test, preds), 4),
        })

    if not all_labels:
        return {
            "walk_forward_auc":     None,
            "walk_forward_acc":     None,
            "walk_forward_logloss": None,
            "n_windows":            0,
            "windows":              [],
            "all_probs":            [],
            "all_labels":           [],
            "error":                "Not enough data for walk-forward backtest",
        }

    overall_auc     = roc_auc_score(all_labels, all_probs)
    overall_acc     = accuracy_score(all_labels, [1 if p >= 0.5 else 0 for p in all_probs])
    overall_logloss = log_loss(all_labels, all_probs)

    # Per-window AUC stats
    window_aucs = [w["auc"] for w in windows]

    return {
        "walk_forward_auc":     round(overall_auc, 4),
        "walk_forward_acc":     round(overall_acc, 4),
        "walk_forward_logloss": round(overall_logloss, 4),
        "wf_auc_mean":          round(float(np.mean(window_aucs)), 4),
        "wf_auc_std":           round(float(np.std(window_aucs)), 4),
        "wf_auc_min":           round(float(np.min(window_aucs)), 4),
        "wf_auc_max":           round(float(np.max(window_aucs)), 4),
        "n_windows":            len(windows),
        "windows":              windows,
        "all_probs":            all_probs,
        "all_labels":           all_labels,
    }


# ── PRODUCTION TRAINER ─────────────────────────────────────────────

def train_on_full_history(
    X: pd.DataFrame,
    y: pd.Series,
    model_kwargs: Optional[Dict] = None,
) -> Tuple[LogisticRegression, StandardScaler]:
    """
    Train the production model on ALL available data.

    Use walk_forward_backtest() to get the honest AUC estimate —
    never evaluate this model on the same data it was trained on.
    """
    if model_kwargs is None:
        model_kwargs = dict(C=0.1, max_iter=1000,
                            class_weight="balanced", random_state=42)

    scaler = StandardScaler()
    model  = LogisticRegression(**model_kwargs)
    model.fit(scaler.fit_transform(X), y)
    return model, scaler
