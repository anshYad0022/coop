# pipeline/features.py — CUPRUM v6
# Adds regime-aware features on top of the original 16.
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LAG_DAYS

FEATURE_COLS = [
    # Original 16
    "copper_ret1", "usd_ret1", "bdi_ret1", "inventory_ret1",
    "copper_ret1_roll7", "copper_ret1_roll30",
    "usd_ret1_roll7", "usd_ret1_roll30",
    "bdi_ret1_roll7", "bdi_ret1_roll30",
    "inventory_ret1_roll7", "inventory_ret1_roll30",
    "copper_mom7", "copper_mom30",
    "pmi_dev", "pmi_chg3m",
    # New regime features (Fix 3)
    "copper_vol_30",
    "copper_vol_ratio",
    "copper_above_ma90",
    "usd_trend",
    "bdi_copper_div",
]

_MIN_COVERAGE = 0.50


def merge_datasets(dfs):
    base = dfs["copper"].copy()
    base.index = pd.to_datetime(base.index)
    for name, df in dfs.items():
        if name == "copper":
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        base = base.join(df.reindex(base.index).ffill(), how="left")
    return base


def add_returns(df):
    for col in ["copper", "usd", "bdi", "inventory"]:
        if col in df.columns:
            df[f"{col}_ret1"] = np.log(df[col] / df[col].shift(1))
    return df


def add_lag_features(df):
    for lag in LAG_DAYS:
        for col in ["copper_ret1", "usd_ret1", "bdi_ret1", "inventory_ret1"]:
            if col in df.columns:
                df[f"{col}_roll{lag}"] = df[col].rolling(lag).mean()
        if "copper" in df.columns:
            df[f"copper_mom{lag}"] = df["copper"] / df["copper"].shift(lag) - 1
    return df


def add_pmi_features(df):
    if "pmi" in df.columns:
        df["pmi_dev"]   = df["pmi"] - 50
        df["pmi_chg3m"] = df["pmi"].diff(63)
    return df


def add_regime_features(df):
    """Regime-aware features — tell the model what kind of market it's in."""
    if "copper" in df.columns:
        df["copper_vol_30"] = df["copper_ret1"].rolling(30).std()
        short_vol = df["copper_ret1"].rolling(7).std()
        long_vol  = df["copper_ret1"].rolling(90).std()
        df["copper_vol_ratio"] = short_vol / (long_vol + 1e-8)
        df["copper_above_ma90"] = (
            df["copper"] > df["copper"].rolling(90).mean()
        ).astype(float)

    if "usd" in df.columns:
        usd_ma20 = df["usd"].rolling(20).mean()
        usd_ma60 = df["usd"].rolling(60).mean()
        df["usd_trend"] = np.sign(usd_ma20 - usd_ma60)

    if "bdi" in df.columns and "copper" in df.columns:
        bdi_norm    = df["bdi"]    / (df["bdi"].rolling(90).mean() + 1e-8)
        copper_norm = df["copper"] / (df["copper"].rolling(90).mean() + 1e-8)
        df["bdi_copper_div"] = bdi_norm - copper_norm

    return df


def build_label(df, horizon=30):
    df["future_ret"] = df["copper"].shift(-horizon) / df["copper"] - 1
    df["label"]      = (df["future_ret"] > 0).astype(int)
    return df


def build_features(dfs, horizon=30):
    df = merge_datasets(dfs)
    df = add_returns(df)
    df = add_lag_features(df)
    df = add_pmi_features(df)
    df = add_regime_features(df)
    df = build_label(df, horizon=horizon)

    available = [c for c in FEATURE_COLS if c in df.columns]

    n_total = len(df)
    good_cols, dropped_cols = [], []
    for col in available:
        coverage = df[col].notna().sum() / n_total
        if coverage >= _MIN_COVERAGE:
            good_cols.append(col)
        else:
            dropped_cols.append(col)

    if dropped_cols:
        print(f"[features] Dropping sparse columns (coverage < {_MIN_COVERAGE*100:.0f}%): "
              f"{dropped_cols}")

    if not good_cols:
        good_cols = available

    df_model = df[good_cols + ["label", "future_ret"]].dropna()

    if df_model["label"].nunique() < 2:
        print("[features] WARNING: single class detected — switching to median-split label.")
        df_model = df[good_cols + ["future_ret"]].dropna().copy()
        df_model["label"] = (df_model["future_ret"] > df_model["future_ret"].median()).astype(int)

    X = df_model[good_cols]
    y = df_model["label"]
    return df, X, y
