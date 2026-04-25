# config.py — CUPRUM Intelligence Platform v4
import os

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_RAW       = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
DATA_CACHE     = os.path.join(BASE_DIR, "data", "cache")
DATA_SNAPSHOTS = os.path.join(BASE_DIR, "data", "snapshots")
MODEL_DIR      = os.path.join(BASE_DIR, "models")

for d in [DATA_RAW, DATA_PROCESSED, DATA_CACHE, DATA_SNAPSHOTS, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

MODEL_PATH  = os.path.join(MODEL_DIR, "copper_logistic.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

LAG_DAYS     = [7, 30]
TRAIN_SPLIT  = 0.80

COPPER_TICKER  = "HG=F"
USD_TICKER     = "DX-Y.NYB"
GOLD_TICKER    = "GC=F"
VIX_TICKER     = "^VIX"
PMI_FILE       = "pmi_china.csv"
INVENTORY_FILE = "lme_inventory.csv"
BDI_FILE       = "bdi.csv"

# FRED series IDs (free CSV download, no API key required)
FRED_PMI_SERIES       = "CHNMAN"   # China NBS Manufacturing PMI
FRED_INVENTORY_SERIES = "LMIHGG"   # LME Copper Inventories (Tonnes)

ALLOWED_HORIZONS = (7, 15, 30)
DEFAULT_HORIZON  = 30

EMPLOYEES = {
    "analyst": {"password": "cuprum2024",  "role": "Analyst",       "name": "Alex Morgan"},
    "trader":  {"password": "copper@123",  "role": "Trader",        "name": "Sam Chen"},
    "admin":   {"password": "blackrock!",  "role": "Administrator", "name": "Jordan Patel"},
}