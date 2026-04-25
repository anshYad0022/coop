"""pipeline/orchestrator.py — single entry point"""
from pipeline.ingestion  import load_all, load_realtime
from pipeline.validation import validate_all
from pipeline.features   import build_features

def run_pipeline(horizon: int = 30):
    raw  = load_all()
    clean, reports = validate_all(raw)
    df_full, X, y = build_features(clean, horizon=horizon)
    return df_full, X, y, reports

def get_live_prices() -> dict:
    return load_realtime()