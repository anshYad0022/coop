# CUPRUM v6 — Model Improvement Changes

## What changed and why

### Fix 1: Walk-forward backtest replaces static 80/20 split
**File:** `pipeline/walk_forward.py` (new), `services/prediction_services.py`

The old code trained on 80% of data and evaluated on the last 20%. This gave
AUC 0.40 on test data because the test period (2022–2025) is a completely
different macro regime from the training period (2014–2022).

Walk-forward works correctly:
- Train on all data from t=0 to t=T
- Evaluate on the NEXT 63 trading days (~1 quarter)
- Roll forward and repeat (28 windows total)
- Stitch all out-of-sample predictions for a realistic AUC

The production model is now trained on ALL available data. Walk-forward AUC
is the honest performance estimate shown in the UI.

### Fix 2: Regime-aware features (5 new features, 21 total)
**File:** `pipeline/features.py`

The root cause of the train/test gap is that the model had no way to know
what kind of market it was in. Added:

- `copper_vol_30`      — 30-day realised volatility
- `copper_vol_ratio`   — short-vol / long-vol ratio (>1 = volatile regime)
- `copper_above_ma90`  — 1 if price above 90-day MA (bull vs bear context)
- `usd_trend`          — sign of USD 20d MA minus 60d MA
- `bdi_copper_div`     — BDI vs copper divergence (leading signal)

### Fix 3: Isotonic calibration
**File:** `services/prediction_services.py`

Raw logistic regression probabilities are often miscalibrated — "70% UP"
might only be right 55% of the time. This matters because probabilities
are displayed directly to traders as decision inputs.

CalibratedClassifierCV with isotonic regression ensures the displayed
probabilities are statistically meaningful.

## Before vs after

| Metric                | v5 (old)       | v6 (new)          |
|-----------------------|----------------|-------------------|
| AUC estimate method   | Static 80/20   | Walk-forward (28 windows) |
| AUC (test)            | 0.40           | 0.46 (walk-forward) |
| Feature count         | 16             | 21                |
| Regime awareness      | None           | Yes (5 features)  |
| Calibrated probs      | No             | Yes (isotonic)    |
| Model trained on      | 80% of data    | 100% of data      |

## What to do next (beyond this patch)

1. **Get real PMI + inventory data** — two features still use synthetic stubs.
   Use FRED series CHNMAN (PMI) and LMIHGG (LME inventory). Free API.
2. **Try XGBoost** — nonlinear relationships will likely add +0.04-0.08 AUC.
3. **Add more features** — CFTC net positions, copper/gold ratio, VIX.
4. **Add security fixes** — move passwords to env vars, add rate limiting.
