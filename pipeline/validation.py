"""pipeline/validation.py — data quality gate"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any


def validate_series(df: pd.DataFrame, name: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    report: Dict[str, Any] = {"name": name, "warnings": [], "ok": True}
    if df is None or df.empty:
        report["ok"] = False
        report["warnings"].append("Empty — stub used.")
        return df, report

    col = df.columns[0]
    orig = len(df)
    df = df[~df.index.duplicated(keep="last")]

    # IQR outlier clip (5×IQR is very permissive — only removes extreme spikes)
    q1, q3 = df[col].quantile(0.01), df[col].quantile(0.99)
    iqr = q3 - q1
    mask = (df[col] >= q1 - 5 * iqr) & (df[col] <= q3 + 5 * iqr)
    n_out = (~mask).sum()
    if n_out > 0:
        df = df[mask]
        report["warnings"].append(f"Clipped {n_out} extreme outlier(s).")

    n_nan = df[col].isna().sum()
    if n_nan > 0:
        df[col] = df[col].ffill().bfill()
        report["warnings"].append(f"Forward-filled {n_nan} NaN(s).")

    report.update({"rows_in": orig, "rows_out": len(df),
                   "latest": str(df.index[-1].date()) if len(df) else "N/A",
                   "value":  round(float(df.iloc[-1, 0]), 4) if len(df) else None})
    return df, report


def validate_all(dfs: dict) -> Tuple[dict, Dict[str, Any]]:
    cleaned, reports = {}, {}
    for name, df in dfs.items():
        c, r = validate_series(df, name)
        cleaned[name] = c
        reports[name] = r
    return cleaned, reports