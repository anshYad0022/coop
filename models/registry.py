# models/registry.py
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.features import FEATURE_COLS

_LABELS = {
    "bdi_ret1_roll7":        "Baltic Dry Index · 7d trend",
    "bdi_ret1_roll30":       "Baltic Dry Index · 30d trend",
    "inventory_ret1_roll7":  "LME Inventory · 7d change",
    "inventory_ret1_roll30": "LME Inventory · 30d change",
    "usd_ret1_roll7":        "USD Strength · 7d",
    "usd_ret1_roll30":       "USD Strength · 30d",
    "pmi_dev":               "China PMI vs Neutral 50",
    "pmi_chg3m":             "PMI 3-Month Momentum",
    "copper_mom7":           "Copper Momentum · 7d",
    "copper_mom30":          "Copper Momentum · 30d",
    "copper_ret1":           "Copper Daily Return",
    "usd_ret1":              "USD Daily Move",
    "bdi_ret1":              "BDI Daily Move",
    "inventory_ret1":        "Inventory Daily Change",
    "copper_ret1_roll7":     "Copper Avg Return · 7d",
    "copper_ret1_roll30":    "Copper Avg Return · 30d",
}


def predict_latest(model, scaler, X, df_full, horizon=30):
    available = [c for c in FEATURE_COLS if c in X.columns]
    last_row  = X[available].dropna().iloc[[-1]]
    pred_date = last_row.index[0]

    X_sc  = scaler.transform(last_row)
    prob  = float(model.predict_proba(X_sc)[0, 1])
    direction = "UP" if prob >= 0.5 else "DOWN"
    confidence = ("High" if abs(prob - 0.5) >= 0.20 else
                  "Medium" if abs(prob - 0.5) >= 0.10 else "Low")

    coefs   = model.coef_[0]
    vals_sc = X_sc[0]
    contrib = {f: vals_sc[i] * coefs[i] for i, f in enumerate(available)}
    top     = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]

    drivers = []
    for feat, val in top:
        label   = _LABELS.get(feat, feat)
        bullish = val > 0
        if "usd" in feat: bullish = not bullish
        drivers.append({"label": label, "bullish": bullish, "value": round(val, 5)})

    copper_recent = df_full["copper"].dropna().tail(90)
    sparkline = [{"date": str(d.date()), "price": round(float(p), 4)}
                 for d, p in zip(copper_recent.index, copper_recent.values)]

    def latest(col):
        if col in df_full.columns:
            s = df_full[col].dropna()
            return round(float(s.iloc[-1]), 4) if len(s) else None
        return None

    return {
        "date": str(pred_date.date()), "direction": direction,
        "probability": round(prob, 4), "prob_pct": round(prob * 100, 1),
        "confidence": confidence, "horizon": horizon,
        "drivers": drivers, "sparkline": sparkline,
        "indicators": {
            "copper":    latest("copper"), "usd":       latest("usd"),
            "bdi":       latest("bdi"),    "inventory": latest("inventory"),
            "pmi":       latest("pmi"),
        },
    }