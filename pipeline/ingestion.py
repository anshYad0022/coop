"""
pipeline/ingestion.py  — CUPRUM v7
====================================
Real data sources:
  - Copper, USD, VIX, Gold  → yfinance
  - BDI                     → stooq.com (free CSV, no auth needed)
  - China PMI               → FRED series CHNMAN (free CSV, no auth)
  - LME Inventory           → FRED series LMIHGG (free CSV, no auth)
  - CFTC Net Positions      → CFTC public reporting API (copper COT)

Load order:  memory cache → primary source → snapshot → stub
"""
from __future__ import annotations
import json, os, time, warnings
from io import StringIO
from typing import Any, Dict, Optional
import urllib.request

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_RAW, DATA_SNAPSHOTS,
                    COPPER_TICKER, USD_TICKER, GOLD_TICKER, VIX_TICKER,
                    PMI_FILE, INVENTORY_FILE, BDI_FILE,
                    FRED_PMI_SERIES, FRED_INVENTORY_SERIES)

# ── IN-PROCESS MEMORY CACHE ────────────────────────────────────────
_MEM_CACHE: Dict[str, tuple] = {}

_MEM_TTL = {
    "copper":    4 * 3600,
    "usd":       4 * 3600,
    "gold":      4 * 3600,
    "vix":       4 * 3600,
    "bdi":       24 * 3600,
    "pmi":       7 * 24 * 3600,
    "inventory": 7 * 24 * 3600,
    "cftc":      7 * 24 * 3600,
}
_DEFAULT_MEM_TTL = 6 * 3600

_SNAP_TTL = {
    "copper":    4,
    "usd":       4,
    "gold":      4,
    "vix":       4,
    "bdi":       24,
    "pmi":       168,
    "inventory": 168,
    "cftc":      168,
}

def _mem_get(name):
    if name not in _MEM_CACHE:
        return None
    df, ts = _MEM_CACHE[name]
    if time.time() - ts > _MEM_TTL.get(name, _DEFAULT_MEM_TTL):
        del _MEM_CACHE[name]
        return None
    return df

def _mem_set(name, df):
    _MEM_CACHE[name] = (df, time.time())

# ── HELPERS ───────────────────────────────────────────────────────

def _tidy(df, col):
    df = df[[col]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    return df

def _stub(name, base=4.0, vol=0.015, seed=None, periods=2600):
    rng = np.random.default_rng(seed if seed else abs(hash(name)) % (2**31))
    dates = pd.bdate_range(start="2014-01-01", periods=periods)
    prices = base * np.exp(np.cumsum(rng.normal(0, vol, periods)))
    return pd.DataFrame({name: prices}, index=dates)

def _http_get(url, timeout=15):
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; CUPRUM/7.0)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="ignore")
    except Exception:
        return None

# ── DISK SNAPSHOT ─────────────────────────────────────────────────

def _snap_path(name):
    return os.path.join(DATA_SNAPSHOTS, f"{name}.parquet")

def _meta_path(name):
    return os.path.join(DATA_SNAPSHOTS, f"{name}.meta.json")

def _save_snap(df, name, source="unknown"):
    try:
        df.to_parquet(_snap_path(name))
        meta = {
            "name": name, "source": source, "rows": len(df),
            "date_start":  str(df.index[0].date())  if not df.empty else None,
            "date_end":    str(df.index[-1].date()) if not df.empty else None,
            "written_at":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "written_epoch": time.time(),
        }
        with open(_meta_path(name), "w") as f:
            json.dump(meta, f, indent=2)
    except Exception:
        pass

def _load_snap(name, max_age_h=None):
    p = _snap_path(name)
    if not os.path.exists(p):
        return None
    ttl_h = max_age_h if max_age_h is not None else _SNAP_TTL.get(name, 24)
    if (time.time() - os.path.getmtime(p)) / 3600 > ttl_h:
        return None
    try:
        df = pd.read_parquet(p)
        return df if not df.empty else None
    except Exception:
        return None

def _load_snap_any_age(name):
    p = _snap_path(name)
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_parquet(p)
        return df if not df.empty else None
    except Exception:
        return None

def snap_info(name):
    mp = _meta_path(name)
    if os.path.exists(mp):
        try:
            with open(mp) as f:
                return json.load(f)
        except Exception:
            pass
    p = _snap_path(name)
    if os.path.exists(p):
        return {"name": name, "written_epoch": os.path.getmtime(p), "source": "unknown"}
    return {}

# ── YFINANCE ──────────────────────────────────────────────────────

def _yf(ticker, col="Close"):
    try:
        import yfinance as yf
        for period in ("10y", "15y"):
            raw = yf.download(ticker, period=period, auto_adjust=True,
                              progress=False, threads=False)
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if col not in raw.columns:
                continue
            df = _tidy(raw, col)
            if not df.empty:
                return df
    except Exception:
        pass
    return None

def _yf_realtime(tickers, period="5d", interval="1h"):
    out = {t: None for t in tickers}
    try:
        import yfinance as yf
        if len(tickers) == 1:
            raw = yf.download(tickers[0], period=period, interval=interval,
                              auto_adjust=True, progress=False)
            s = pd.to_numeric(raw["Close"], errors="coerce").dropna()
            out[tickers[0]] = float(s.iloc[-1]) if not s.empty else None
        else:
            raw = yf.download(tickers, period=period, interval=interval,
                              auto_adjust=True, progress=False,
                              group_by="ticker", threads=False)
            for t in tickers:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        s = raw[t]["Close"]
                    else:
                        s = raw["Close"]
                    s = pd.to_numeric(s, errors="coerce").dropna()
                    out[t] = float(s.iloc[-1]) if not s.empty else None
                except Exception:
                    pass
    except Exception:
        pass
    return out

# ── CSV FALLBACK ──────────────────────────────────────────────────

def _csv(filename, date_col, value_col):
    path = os.path.join(DATA_RAW, filename)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, parse_dates=[date_col])
        df = df.rename(columns={date_col: "date"}).set_index("date")
        return _tidy(df, value_col)
    except Exception:
        return None

# ── FRED CSV (free, no API key) ───────────────────────────────────

def _fred_csv(series_id, col_name):
    """
    Download a FRED series via the public CSV endpoint — no API key needed.
    URL: https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    content = _http_get(url, timeout=20)
    if not content:
        return None
    try:
        df = pd.read_csv(StringIO(content))
        df.columns = ["date", col_name]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).set_index("date")
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
        df = df.dropna()
        df.index = df.index.tz_localize(None)
        df.sort_index(inplace=True)
        return df if not df.empty else None
    except Exception:
        return None

# ── STOOQ CSV (BDI) ──────────────────────────────────────────────

def _stooq_bdi():
    """
    Fetch Baltic Dry Index daily history from stooq.com.
    stooq symbol: bdi   (Yahoo Finance does NOT carry BDI)
    """
    url = "https://stooq.com/q/d/l/?s=bdi&i=d"
    content = _http_get(url, timeout=20)
    if not content:
        return None
    try:
        df = pd.read_csv(StringIO(content))
        if "Date" not in df.columns or "Close" not in df.columns:
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date")
        df = df[["Close"]].rename(columns={"Close": "bdi"})
        df["bdi"] = pd.to_numeric(df["bdi"], errors="coerce")
        df = df.dropna()
        df.index = df.index.tz_localize(None)
        df.sort_index(inplace=True)
        return df if not df.empty else None
    except Exception:
        return None

# ── CFTC COPPER COT DATA ─────────────────────────────────────────

def _parse_cftc_df(raw):
    raw.columns = [c.strip().lower().replace(" ", "_") for c in raw.columns]
    date_col = next(
        (c for c in raw.columns if "report_date" in c or "date" in c), None)
    mm_long_col = next(
        (c for c in raw.columns
         if "money_manager" in c and "long" in c
         and "spread" not in c and "change" not in c), None)
    mm_short_col = next(
        (c for c in raw.columns
         if "money_manager" in c and "short" in c
         and "spread" not in c and "change" not in c), None)
    oi_col = next(
        (c for c in raw.columns
         if "open_interest" in c and "change" not in c), None)

    if not (date_col and mm_long_col and mm_short_col and oi_col):
        return None

    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw = raw.dropna(subset=[date_col]).set_index(date_col)
    raw.index = raw.index.tz_localize(None)
    for c in [mm_long_col, mm_short_col, oi_col]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=[mm_long_col, mm_short_col, oi_col])
    raw["cftc_net"] = (
        (raw[mm_long_col] - raw[mm_short_col])
        / (raw[oi_col] + 1e-6)
    )
    df = raw[["cftc_net"]].sort_index()
    return df if not df.empty else None

def _cftc_copper():
    """
    CFTC disaggregated COT for COMEX Copper Grade #1 (code 085691).
    Returns cftc_net = (MM Long - MM Short) / Open Interest  ∈ [-1, +1].
    """
    frames = []
    for dataset in [
        "rpt_cot_disagg_fut_only_2016_to_present",
        "rpt_cot_disagg_fut_only_1995_to_2016",
    ]:
        url = (
            f"https://publicreporting.cftc.gov/api/explore/dataset/"
            f"{dataset}/exports/csv"
            f"?refine.commodity_code=085691&limit=1500&timezone=UTC"
        )
        content = _http_get(url, timeout=25)
        if content:
            try:
                df = pd.read_csv(StringIO(content), sep=";")
                parsed = _parse_cftc_df(df)
                if parsed is not None and not parsed.empty:
                    frames.append(parsed)
            except Exception:
                pass

    if not frames:
        return None
    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined if not combined.empty else None

# ══ PUBLIC LOADERS ════════════════════════════════════════════════

def load_copper():
    name = "copper"
    df = _mem_get(name)
    if df is not None: return df
    df = _yf(COPPER_TICKER)
    if df is not None:
        df.columns = [name]; _save_snap(df, name, "yfinance"); _mem_set(name, df); return df
    df = _csv("copper_price.csv", "date", "copper")
    if df is not None:
        _save_snap(df, name, "csv"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    df = _stub(name, base=4.2, vol=0.014, seed=42)
    _mem_set(name, df); return df

def load_usd():
    name = "usd"
    df = _mem_get(name)
    if df is not None: return df
    df = _yf(USD_TICKER)
    if df is not None:
        df.columns = [name]; _save_snap(df, name, "yfinance"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    df = _stub(name, base=100.0, vol=0.004, seed=7)
    _mem_set(name, df); return df

def load_gold():
    """COMEX Gold futures (GC=F) — for copper/gold ratio feature."""
    name = "gold"
    df = _mem_get(name)
    if df is not None: return df
    df = _yf(GOLD_TICKER)
    if df is not None:
        df.columns = [name]; _save_snap(df, name, "yfinance"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    df = _stub(name, base=1900.0, vol=0.010, seed=88)
    _mem_set(name, df); return df

def load_vix():
    """CBOE VIX (^VIX) — equity implied vol / risk aversion proxy."""
    name = "vix"
    df = _mem_get(name)
    if df is not None: return df
    df = _yf(VIX_TICKER)
    if df is not None:
        df.columns = [name]; _save_snap(df, name, "yfinance"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    rng = np.random.default_rng(77)
    dates = pd.bdate_range(start="2014-01-01", periods=2600)
    vix = np.clip(20 + np.cumsum(rng.normal(0, 0.5, len(dates))), 10, 80)
    df = pd.DataFrame({"vix": vix}, index=dates)
    _mem_set(name, df); return df

def load_bdi():
    """Baltic Dry Index — stooq.com (Yahoo Finance does NOT carry BDI)."""
    name = "bdi"
    df = _mem_get(name)
    if df is not None: return df
    df = _csv(BDI_FILE, "date", "bdi")
    if df is not None:
        _save_snap(df, name, "csv"); _mem_set(name, df); return df
    # PRIMARY: stooq (replaces Yahoo Finance which lacks BDI)
    df = _stooq_bdi()
    if df is not None and not df.empty:
        print(f"[ingestion] BDI loaded from stooq: {len(df)} rows, "
              f"latest={float(df.iloc[-1,0]):.0f}")
        _save_snap(df, name, "stooq"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    print("[ingestion] BDI: using synthetic stub")
    df = _stub(name, base=1500, vol=0.03, seed=55)
    _mem_set(name, df); return df

def load_pmi():
    """China NBS Manufacturing PMI — FRED series CHNMAN (real data, free)."""
    name = "pmi"
    df = _mem_get(name)
    if df is not None: return df
    df = _csv(PMI_FILE, "date", "pmi")
    if df is not None:
        _save_snap(df, name, "csv"); _mem_set(name, df); return df
    # PRIMARY: FRED free CSV
    df = _fred_csv(FRED_PMI_SERIES, "pmi")
    if df is not None and not df.empty:
        # PMI is monthly — forward-fill to business days for daily alignment
        daily_idx = pd.bdate_range(df.index.min(), df.index.max())
        df = df.reindex(daily_idx).ffill()
        df.index.name = None
        print(f"[ingestion] PMI loaded from FRED ({FRED_PMI_SERIES}): "
              f"{len(df)} rows, latest={float(df.iloc[-1,0]):.1f}")
        _save_snap(df, name, f"fred:{FRED_PMI_SERIES}"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    print("[ingestion] PMI: using synthetic stub")
    rng = np.random.default_rng(13)
    dates = pd.date_range("2014-01-01", periods=130, freq="MS")
    pmi = np.clip(50 + np.cumsum(rng.normal(0, 0.3, len(dates))), 46, 54)
    df = pd.DataFrame({"pmi": pmi}, index=dates)
    _mem_set(name, df); return df

def load_inventory():
    """LME Copper Inventory (tonnes on warrant) — FRED series LMIHGG (real, free)."""
    name = "inventory"
    df = _mem_get(name)
    if df is not None: return df
    df = _csv(INVENTORY_FILE, "date", "inventory")
    if df is not None:
        _save_snap(df, name, "csv"); _mem_set(name, df); return df
    # PRIMARY: FRED free CSV
    df = _fred_csv(FRED_INVENTORY_SERIES, "inventory")
    if df is not None and not df.empty:
        daily_idx = pd.bdate_range(df.index.min(), df.index.max())
        df = df.reindex(daily_idx).ffill()
        df.index.name = None
        print(f"[ingestion] LME Inventory loaded from FRED ({FRED_INVENTORY_SERIES}): "
              f"{len(df)} rows, latest={float(df.iloc[-1,0]):,.0f}t")
        _save_snap(df, name, f"fred:{FRED_INVENTORY_SERIES}"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    print("[ingestion] LME Inventory: using synthetic stub")
    df = _stub(name, base=150_000, vol=0.02, seed=99)
    _mem_set(name, df); return df

def load_cftc():
    """CFTC COT — managed-money net positioning in COMEX Copper futures."""
    name = "cftc"
    df = _mem_get(name)
    if df is not None: return df
    df = _cftc_copper()
    if df is not None and not df.empty:
        daily_idx = pd.bdate_range(df.index.min(), df.index.max())
        df = df.reindex(daily_idx).ffill()
        df.index.name = None
        print(f"[ingestion] CFTC COT loaded: {len(df)} rows, "
              f"latest net={float(df.iloc[-1,0]):.3f}")
        _save_snap(df, name, "cftc_api"); _mem_set(name, df); return df
    df = _load_snap(name)
    if df is None: df = _load_snap_any_age(name)
    if df is not None:
        _mem_set(name, df); return df
    print("[ingestion] CFTC: using synthetic stub")
    rng = np.random.default_rng(61)
    dates = pd.bdate_range(start="2014-01-01", periods=2600)
    net = np.clip(np.cumsum(rng.normal(0, 0.008, len(dates))), -0.5, 0.5)
    df = pd.DataFrame({"cftc_net": net}, index=dates)
    _mem_set(name, df); return df

def load_all():
    return {
        "copper":    load_copper(),
        "usd":       load_usd(),
        "gold":      load_gold(),
        "vix":       load_vix(),
        "pmi":       load_pmi(),
        "inventory": load_inventory(),
        "bdi":       load_bdi(),
        "cftc":      load_cftc(),
    }

def load_realtime():
    result = {
        "copper": None, "usd": None, "bdi": None, "lme": None,
        "pmi": None, "vix": None, "gold": None, "cftc_net": None,
        "ts": None, "bdi_source": "live",
    }
    try:
        prices = _yf_realtime(
            [COPPER_TICKER, USD_TICKER, GOLD_TICKER, VIX_TICKER],
            period="5d", interval="1h",
        )
        cu   = prices.get(COPPER_TICKER)
        usd  = prices.get(USD_TICKER)
        gold = prices.get(GOLD_TICKER)
        vix  = prices.get(VIX_TICKER)
        result["copper"] = round(cu,   4) if cu   else None
        result["usd"]    = round(usd,  2) if usd  else None
        result["gold"]   = round(gold, 2) if gold else None
        result["vix"]    = round(vix,  2) if vix  else None
        result["ts"]     = time.strftime("%H:%M UTC")
    except Exception as e:
        result["error"] = str(e)
        result["ts"]    = time.strftime("%H:%M UTC")

    if result["bdi"] is None:
        snap = _load_snap_any_age("bdi")
        if snap is not None and not snap.empty:
            result["bdi"]        = round(float(snap.iloc[-1, 0]), 0)
            result["bdi_source"] = "snapshot"

    cftc_snap = _load_snap_any_age("cftc")
    if cftc_snap is not None and not cftc_snap.empty:
        result["cftc_net"] = round(float(cftc_snap.iloc[-1, 0]), 4)

    return result

def cache_status():
    out = {}
    for name in ["copper", "usd", "gold", "vix", "bdi", "pmi", "inventory", "cftc"]:
        info = snap_info(name)
        mem  = name in _MEM_CACHE
        mem_age_s = round(time.time() - _MEM_CACHE[name][1], 0) if mem else None
        out[name] = {**info, "in_memory": mem, "mem_age_s": mem_age_s}
    return out