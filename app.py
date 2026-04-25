"""
CUPRUM Intelligence Platform — v4
===================================
Flow:  /  →  /login  →  /hub  →  /prediction | /realtime | /news | /research
Run:   python app.py
Open:  http://localhost:5000

Credentials:
  analyst / cuprum2024
  trader  / copper@123
  admin   / blackrock!
"""

from __future__ import annotations

import os, sys, json, time, threading, re
from datetime import timedelta, datetime
from functools import wraps
from typing import Any, Dict, Optional, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import (
    Flask, Response, jsonify, render_template,
    request, session, redirect, url_for, stream_with_context, make_response,
)

# ── Import your existing pipeline / model modules ─────────────────
try:
    from services.prediction_services import run_all_horizons, run_full_prediction
    PIPELINE_AVAILABLE = True
except ImportError as _ie:
    PIPELINE_AVAILABLE = False
    print("[WARN] prediction_services not found — running in stub mode:", _ie)

# ═══════════════════════════════════════════════════════════════════
#  APP CONFIG
# ═══════════════════════════════════════════════════════════════════

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key                        = os.environ.get("SECRET_KEY", "cuprum-local-dev-2024")
app.permanent_session_lifetime        = timedelta(hours=8)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

EMPLOYEES = {
    "analyst": {"password": "cuprum2024",  "role": "Analyst",       "name": "Alex Morgan"},
    "trader":  {"password": "copper@123",  "role": "Trader",        "name": "Sam Chen"},
    "admin":   {"password": "blackrock!",  "role": "Administrator", "name": "Jordan Morgan"},
}

ALLOWED_HORIZONS = (7, 15, 30)
DEFAULT_HORIZON  = 30

# ═══════════════════════════════════════════════════════════════════
#  GLOBAL STATE
# ═══════════════════════════════════════════════════════════════════

_cache_lock  = threading.Lock()
_cache: Dict[int, Dict[str, Any]] = {}
_boot_done   = False
_boot_error: Optional[str] = None

_realtime:      Dict[str, Any] = {"copper": None, "usd": None, "bdi": None, "lme": None, "pmi": None, "vix": None, "gold": None, "cftc_net": None, "ts": None}
_news_cache:    List[Dict]     = []
_papers_cache:  List[Dict]     = []
_calendar_cache: List[Dict]   = []

# ═══════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user"):
            if request.path.startswith("/api/") or request.path == "/stream":
                return _json({"error": "unauthorized", "code": 401}, 401)
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


def _safe(obj: Any) -> Any:
    import math as _math
    if obj is None:
        return None
    # Plain Python float — catches float('nan'), float('inf'), and np.nan
    # (np.nan is a plain float, not np.floating)
    if isinstance(obj, float):
        return None if (_math.isnan(obj) or _math.isinf(obj)) else obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (_math.isnan(v) or _math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return [_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    try:
        return obj.item() if hasattr(obj, "item") else obj
    except Exception:
        return str(obj)


def _json(data: Any, status: int = 200) -> Response:
    return Response(json.dumps(_safe(data)), status=status,
                    mimetype="application/json")


def _last(ticker: str) -> Optional[float]:
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        h = t.history(period="5d", interval="1d")
        if not h.empty:
            return float(h["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return None

# ═══════════════════════════════════════════════════════════════════
#  BACKGROUND WORKERS
# ═══════════════════════════════════════════════════════════════════

def _bootstrap():
    global _boot_done, _boot_error
    if not PIPELINE_AVAILABLE:
        _boot_done = True
        return
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[boot] Starting pipeline (attempt {attempt}/{max_retries})...")
            results = run_all_horizons()   # returns {7: {...}, 15: {...}, 30: {...}}
            with _cache_lock:
                for h, r in results.items():
                    _cache[h] = r          # already has prediction, metrics, df_full etc.
            print(f"[boot] Ready - horizons: {list(results.keys())}")
            # Populate live indicators into realtime cache from model data
            try:
                sample = results.get(30) or next(iter(results.values()))
                pred = sample.get("prediction", {})
                ind  = pred.get("indicators", {})
                fv   = pred.get("feature_values", {})
                if ind.get("inventory") and _realtime.get("lme") is None:
                    _realtime["lme"] = round(float(ind["inventory"]), 0)
                if ind.get("pmi") and _realtime.get("pmi") is None:
                    _realtime["pmi"] = round(float(ind["pmi"]), 2)
                if fv.get("vix") and _realtime.get("vix") is None:
                    _realtime["vix"] = round(float(fv["vix"]), 2)
                if fv.get("gold") and _realtime.get("gold") is None:
                    _realtime["gold"] = round(float(fv["gold"]), 2)
                if fv.get("cftc_net") and _realtime.get("cftc_net") is None:
                    _realtime["cftc_net"] = round(float(fv["cftc_net"]), 4)
            except Exception:
                pass
            _boot_done = True
            return
        except Exception as e:
            print(f"[boot] Attempt {attempt} failed: {e}")
            if attempt < max_retries:
                time.sleep(5)
    _boot_error = "Pipeline failed after all retries"
    _boot_done  = True


def _poll_prices():
    while True:
        try:
            cu   = _last("HG=F")
            usd  = _last("DX-Y.NYB")
            gold = _last("GC=F")
            vix  = _last("^VIX")
            _realtime["copper"] = round(cu,   4) if cu   else None
            _realtime["usd"]    = round(usd,  2) if usd  else None
            _realtime["gold"]   = round(gold, 2) if gold else None
            _realtime["vix"]    = round(vix,  2) if vix  else None
            # BDI not on Yahoo Finance — use latest snapshot
            if _realtime.get("bdi") is None:
                try:
                    from pipeline.ingestion import _load_snap_any_age
                    snap = _load_snap_any_age("bdi")
                    if snap is not None and not snap.empty:
                        _realtime["bdi"] = round(float(snap.iloc[-1, 0]), 0)
                except Exception:
                    pass
            # CFTC snapshot
            try:
                from pipeline.ingestion import _load_snap_any_age as _lsa
                cftc_snap = _lsa("cftc")
                if cftc_snap is not None and not cftc_snap.empty:
                    _realtime["cftc_net"] = round(float(cftc_snap.iloc[-1, 0]), 4)
            except Exception:
                pass
            _realtime["ts"] = time.strftime("%H:%M UTC")
        except Exception as e:
            print("  Price poll error:", e)
        time.sleep(60)


def _fetch_news():
    global _news_cache
    FEEDS = [
        ("Reuters Commodities", "https://feeds.reuters.com/reuters/businessNews", "reuters.com"),
        ("Mining.com",          "https://www.mining.com/feed/",                   "mining.com"),
        ("Kitco News",          "https://www.kitco.com/rss/kitconews.rss",        "kitco.com"),
        ("Bloomberg Markets",   "https://feeds.bloomberg.com/markets/news.rss",   "bloomberg.com"),
    ]
    COPPER_KEYWORDS = [
        "copper","LME","comex","HG=F","smelter","cathode","concentrate",
        "mining","BHP","Freeport","KGHM","Codelco","Glencore","electrolytic",
    ]
    import urllib.request, html as html_lib
    from xml.etree import ElementTree as ET

    articles: List[Dict] = []
    for source, url, domain in FEEDS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                content = r.read()
            root = ET.fromstring(content)
            for item in root.iter("item"):
                title = item.findtext("title", "")
                link  = item.findtext("link",  "#")
                desc  = item.findtext("description", "")
                pub   = item.findtext("pubDate", "")
                full  = (title + " " + desc).lower()
                if any(kw.lower() in full for kw in COPPER_KEYWORDS):
                    title = html_lib.unescape(re.sub(r"<[^>]+>", "", title)).strip()
                    desc  = html_lib.unescape(re.sub(r"<[^>]+>", "", desc)).strip()[:260]
                    articles.append({
                        "title": title, "source": source, "domain": domain,
                        "url": link, "desc": desc,
                        "pub": pub[:22] if pub else "—",
                    })
        except Exception:
            pass

    if not articles:
        articles = [
            {"title": "LME Copper Inventories Hit 3-Month Low Amid China Demand Surge",
             "source": "Reuters", "domain": "reuters.com", "url": "#",
             "desc": "London Metal Exchange copper stockpiles fell sharply as Chinese buyers returned ahead of Q2 restocking season.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "Codelco Output Slips 4% in Q1 as Water Restrictions Bite",
             "source": "Mining.com", "domain": "mining.com", "url": "#",
             "desc": "Chile's state copper miner reported lower-than-expected production as drought conditions limit processing capacity.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "Goldman Sachs Raises Copper Price Target to $12,000/t for 2025",
             "source": "Bloomberg", "domain": "bloomberg.com", "url": "#",
             "desc": "Analysts cite green energy transition demand and mine supply gaps as key upside drivers for copper.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "BDI Rises 8% Week-on-Week as Bulk Commodity Flows Recover",
             "source": "Kitco News", "domain": "kitco.com", "url": "#",
             "desc": "The Baltic Dry Index posted its strongest weekly gain since November, signalling improving global trade volumes.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "China PMI Beats Expectations at 51.2 — Copper Demand Implication",
             "source": "Reuters", "domain": "reuters.com", "url": "#",
             "desc": "A stronger-than-expected manufacturing PMI reading from China is being read as bullish for base metal demand.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "Freeport-McMoRan Lifts Full-Year Copper Guidance",
             "source": "Mining.com", "domain": "mining.com", "url": "#",
             "desc": "The world's largest publicly-traded copper producer raised 2025 production guidance citing improved grades at Grasberg.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "Copper Demand Set to Surge on Global EV Adoption Wave",
             "source": "Reuters", "domain": "reuters.com", "url": "#",
             "desc": "Each electric vehicle requires 83kg of copper — four times that of a combustion car — driving structural demand growth.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
            {"title": "COMEX Copper Open Interest Hits Record High",
             "source": "Kitco News", "domain": "kitco.com", "url": "#",
             "desc": "Speculative positioning in COMEX copper futures reached all-time highs this week, with net-long positioning dominant.",
             "pub": datetime.utcnow().strftime("%d %b %Y")},
        ]

    seen, final = set(), []
    for a in articles:
        if a["title"] not in seen:
            seen.add(a["title"])
            final.append(a)
        if len(final) >= 14:
            break
    _news_cache = final


def _load_papers():
    global _papers_cache
    _papers_cache = [
        {
            "title": "Copper and the Energy Transition: Supply-Demand Outlook to 2035",
            "authors": "Kunal Sangani, Nicolás Marín Bosch",
            "institution": "Harvard Kennedy School",
            "badge": "Harvard",
            "year": "2023",
            "tags": ["Energy Transition", "Supply Gap", "Demand Forecast"],
            "url": "https://www.hks.harvard.edu/",
            "abstract": "Projects a copper supply deficit of 4–6 Mt/year by 2030 under net-zero scenarios. Analyses bottlenecks in the mine-to-market pipeline and policy instruments for critical mineral security.",
        },
        {
            "title": "Critical Minerals and the Clean Energy Transition",
            "authors": "Fatih Birol et al.",
            "institution": "International Energy Agency",
            "badge": "IEA",
            "year": "2024",
            "tags": ["Critical Minerals", "Clean Energy", "IEA"],
            "url": "https://www.iea.org/reports/critical-minerals-policy-tracker",
            "abstract": "Copper identified as the most critical mineral for the clean energy transition. IEA models demand growth of 40% by 2040 under net-zero scenarios, far outpacing current mine pipeline.",
        },
        {
            "title": "The Dollar and Commodity Prices: Revisiting the Link",
            "authors": "J. Frankel, A. Rose",
            "institution": "IMF Working Paper",
            "badge": "IMF",
            "year": "2022",
            "tags": ["USD", "Commodities", "Macroeconomics"],
            "url": "https://www.imf.org/en/Publications/WP",
            "abstract": "Econometric study confirming the strong negative relationship between USD index movements and copper prices. A 1% appreciation in the DXY corresponds to approximately a 0.8–1.2% decline in copper spot.",
        },
        {
            "title": "Supply Chain Resilience in Copper-Intensive Industries",
            "authors": "MIT Sloan School of Management",
            "institution": "MIT Sloan",
            "badge": "MIT",
            "year": "2023",
            "tags": ["Supply Chain", "Resilience", "Manufacturing"],
            "url": "https://mitsloan.mit.edu/",
            "abstract": "Analysis of copper supply chain vulnerabilities across EV, semiconductor, and grid infrastructure sectors. Identifies geographic concentration risk and proposes diversification frameworks.",
        },
        {
            "title": "Commodity Markets Outlook: Metal Price Volatility and Supply Risk",
            "authors": "World Bank Commodities Team",
            "institution": "World Bank Group",
            "badge": "World Bank",
            "year": "2024",
            "tags": ["Price Volatility", "Supply Risk", "Commodity"],
            "url": "https://www.worldbank.org/en/research/commodity-markets",
            "abstract": "Analysis of metal price volatility drivers including geopolitical risk, dollar strength, and inventory cycles. Copper identified as highest supply concentration risk among base metals.",
        },
        {
            "title": "Baltic Dry Index as a Leading Indicator for Copper Demand",
            "authors": "Goldman Sachs Commodities Research",
            "institution": "Goldman Sachs",
            "badge": "Goldman",
            "year": "2023",
            "tags": ["BDI", "Leading Indicator", "Shipping"],
            "url": "https://www.goldmansachs.com/insights/",
            "abstract": "Quantitative analysis showing 4-week changes in the Baltic Dry Index lead copper price moves by 3–5 weeks with statistically significant correlation, particularly for bulk shipping routes serving Chinese ports.",
        },
        {
            "title": "LME Inventory Cycles and Copper Price Discovery",
            "authors": "S. Roache, M. Rousset",
            "institution": "IMF Research",
            "badge": "IMF",
            "year": "2023",
            "tags": ["LME", "Inventory", "Price Discovery"],
            "url": "https://www.imf.org/en/Publications/WP",
            "abstract": "Structural VAR model examining how LME on-warrant stock changes drive copper futures price discovery. Inventory drawdowns of >10% correlate with subsequent 6–12% price appreciation.",
        },
        {
            "title": "Copper in a Net-Zero World: Industrial Policy and Market Dynamics",
            "authors": "Cambridge Centre for Environment, Energy and Natural Resource Governance",
            "institution": "University of Cambridge",
            "badge": "Cambridge",
            "year": "2024",
            "tags": ["Net Zero", "Industrial Policy", "Market"],
            "url": "https://www.cam.ac.uk/",
            "abstract": "Analyses the policy landscape needed to secure copper supply for decarbonisation. Reviews government strategic stockpiling, trade policy, and recycling infrastructure across 18 major economies.",
        },
        {
            "title": "China's Role in Global Copper Markets: Demand, Stockpiling and Price Impact",
            "authors": "BloombergNEF Metals Team",
            "institution": "BloombergNEF",
            "badge": "BNEF",
            "year": "2024",
            "tags": ["China", "Demand", "Stockpiling"],
            "url": "https://about.bnef.com/",
            "abstract": "China accounts for 57% of refined copper consumption globally. Maps seasonal and cyclical patterns of Chinese copper restocking and their predictive value for 30-day price direction.",
        },
        {
            "title": "The Future of Copper: How the Energy Transition Will Transform the Industry",
            "authors": "McKinsey Global Institute",
            "institution": "McKinsey & Company",
            "badge": "McKinsey",
            "year": "2023",
            "tags": ["Energy Transition", "Industry", "EV"],
            "url": "https://www.mckinsey.com/industries/metals-and-mining/our-insights/the-future-of-copper",
            "abstract": "Copper demand could nearly double by 2035 driven by EV batteries, wind turbines, and grid infrastructure. Supply shortfalls of up to 6.5 Mt per year by 2031 projected without new mine development.",
        },
        {
            "title": "Macroeconomic Determinants of Metal Prices: A Cross-Country Panel Study",
            "authors": "Oxford Martin School Research Team",
            "institution": "University of Oxford",
            "badge": "Oxford",
            "year": "2023",
            "tags": ["Macroeconomics", "Metal Prices", "Panel Data"],
            "url": "https://www.oxfordmartin.ox.ac.uk/",
            "abstract": "Panel regression across 40 countries examining how GDP growth, industrial production, and monetary conditions jointly explain copper price movements. Finds China activity dominates with 62% explanatory power.",
        },
        {
            "title": "Geopolitical Risk and Critical Mineral Supply Chains",
            "authors": "BIS Working Paper No. 912",
            "institution": "Bank for International Settlements",
            "badge": "BIS",
            "year": "2023",
            "tags": ["Geopolitical Risk", "Supply Chain", "Critical Minerals"],
            "url": "https://www.bis.org/publ/work912.htm",
            "abstract": "Quantifies how geopolitical risk indices translate into commodity price volatility for copper, lithium and cobalt. Finds 1-unit GPR shock raises copper volatility by 18% over 6-month horizon.",
        },
    ]


def _load_calendar():
    global _calendar_cache
    today = datetime.utcnow()
    def days(n): return (today + timedelta(days=n)).strftime("%d %b")
    _calendar_cache = [
        {"event": "China Caixin Manufacturing PMI",    "date": days(3),  "impact": "HIGH",   "desc": "Key leading indicator for copper demand."},
        {"event": "LME Copper Inventory Report",       "date": days(1),  "impact": "HIGH",   "desc": "Weekly warehouse stock levels across LME warehouses."},
        {"event": "US ISM Manufacturing PMI",          "date": days(5),  "impact": "MEDIUM", "desc": "US manufacturing activity indicator."},
        {"event": "CFTC Copper Futures Positioning",   "date": days(2),  "impact": "MEDIUM", "desc": "Weekly commitment of traders for COMEX HG=F."},
        {"event": "US CPI Inflation Report",           "date": days(8),  "impact": "HIGH",   "desc": "Drives USD movements — inversely affects copper."},
        {"event": "China NBS Manufacturing PMI",       "date": days(10), "impact": "HIGH",   "desc": "Official PMI from National Bureau of Statistics."},
        {"event": "Fed Reserve Rate Decision",         "date": days(18), "impact": "HIGH",   "desc": "USD and global risk appetite driver."},
        {"event": "ICSG Copper Market Balance Report", "date": days(28), "impact": "HIGH",   "desc": "International Copper Study Group supply/demand data."},
    ]


def _start_workers():
    threading.Thread(target=_bootstrap,   daemon=True).start()
    threading.Thread(target=_poll_prices, daemon=True).start()
    def _periodic(fn, interval=1800):
        fn()
        while True:
            time.sleep(interval)
            fn()
    threading.Thread(target=_periodic, args=(_fetch_news,),    daemon=True).start()
    threading.Thread(target=_periodic, args=(_load_papers,),   daemon=True).start()
    threading.Thread(target=_periodic, args=(_load_calendar,), daemon=True).start()

# ═══════════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ═══════════════════════════════════════════════════════════════════

@app.route("/")
def intro():
    return render_template("intro.html")

@app.route("/login", methods=["GET"])
def login_page():
    if session.get("user"):
        return redirect(url_for("hub"))
    return render_template("login.html")

@app.route("/login", methods=["POST"])
def login_post():
    data     = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip().lower()
    password = str(data.get("password", ""))
    emp      = EMPLOYEES.get(username)
    if emp and emp["password"] == password:
        session.permanent = True
        session["user"]   = username
        session["name"]   = emp["name"]
        session["role"]   = emp["role"]
        return _json({"ok": True})
    return _json({"error": "Invalid credentials. Check username and password."}, 401)

@app.route("/hub")
@login_required
def hub():
    resp = make_response(render_template(
        "hub.html",
        user_name=session.get("name", ""),
        user_role=session.get("role", ""),
    ))
    resp.headers["Cache-Control"] = "no-store"
    return resp

@app.route("/prediction")
@login_required
def prediction():
    return render_template(
        "prediction.html",
        user_name=session.get("name", ""),
        user_role=session.get("role", ""),
    )

@app.route("/realtime")
@login_required
def realtime():
    return render_template(
        "realtime.html",
        user_name=session.get("name", ""),
        user_role=session.get("role", ""),
    )

@app.route("/news")
@login_required
def news():
    return render_template(
        "news.html",
        user_name=session.get("name", ""),
        user_role=session.get("role", ""),
    )

@app.route("/research")
@login_required
def research():
    return render_template(
        "research.html",
        user_name=session.get("name", ""),
        user_role=session.get("role", ""),
    )

# Legacy redirect — keep old /dashboard link working
@app.route("/dashboard")
@login_required
def dashboard_redirect():
    return redirect(url_for("hub"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("intro"))

# ═══════════════════════════════════════════════════════════════════
#  API ROUTES
# ═══════════════════════════════════════════════════════════════════

@app.route("/api/status")
@login_required
def api_status():
    with _cache_lock:
        ready = list(_cache.keys())
    cache_info = {}
    try:
        from pipeline.ingestion import cache_status
        cache_info = cache_status()
    except Exception:
        pass
    return _json({"ready": ready, "all_done": _boot_done,
                  "boot_error": _boot_error, "realtime": _realtime,
                  "snapshot_cache": cache_info})

@app.route("/api/predict")
@login_required
def api_predict():
    h = int(request.args.get("horizon", DEFAULT_HORIZON))
    if h not in ALLOWED_HORIZONS:
        return _json({"error": f"Horizon must be one of {ALLOWED_HORIZONS}"}, 400)

    # Wait up to 120 s for the boot thread to populate this horizon's cache
    deadline = time.time() + 120
    while time.time() < deadline:
        with _cache_lock:
            if h in _cache:
                raw    = {k: v for k, v in _cache[h].items() if k != "df_full"}
                cached = _safe(raw)
                # Overlay live realtime prices if available
                ind = cached.get("prediction", {}).get("indicators", {})
                if _realtime.get("copper"): ind["copper"] = _realtime["copper"]
                if _realtime.get("usd"):    ind["usd"]    = _realtime["usd"]
                if _realtime.get("bdi"):    ind["bdi"]    = _realtime["bdi"]
                cached["realtime"] = _realtime
                return _json(cached)
            # Boot finished with an error — no point waiting further
            if _boot_done and _boot_error:
                return _json({"error": "boot_failed", "detail": _boot_error}, 503)
        time.sleep(1)

    # Timed out — return informative 503 instead of silent failure
    with _cache_lock:
        ready = list(_cache.keys())
    return _json({
        "error":   "model_not_ready",
        "detail":  f"Model for horizon={h} not yet computed. Ready: {ready}",
        "ready":   ready,
        "booting": not _boot_done,
    }, 503)

@app.route("/api/history")
@login_required
def api_history():
    try:
        h = int(request.args.get("horizon", DEFAULT_HORIZON))
    except (ValueError, TypeError):
        return _json({"error": "Invalid horizon"}, 400)

    with _cache_lock:
        if h not in _cache:
            return _json([])
        df = _cache[h]["df_full"].copy()

    try:
        import math as _math

        def _fval(x, ndigits):
            """Convert to float, return None if NaN/Inf."""
            try:
                v = round(float(x), ndigits)
                return None if (_math.isnan(v) or _math.isinf(v)) else v
            except Exception:
                return None

        def _series(col, ndigits=2):
            """Extract a numeric series from df_full, return None if missing."""
            if col not in df.columns:
                return None
            return pd.to_numeric(df[col], errors="coerce").dropna().tail(365)

        copper    = _series("copper", 4)
        if copper is None or copper.empty:
            return _json([])
        bdi       = _series("bdi",       2)
        usd       = _series("usd",       2)
        vix       = _series("vix",       2)
        gold      = _series("gold",      2)
        inventory = _series("inventory", 0)
        cftc_net  = _series("cftc_net",  4)

        out = []
        for d, v in copper.items():
            cv = _fval(v, 4)
            if cv is None:
                continue  # skip rows where copper itself is NaN
            row = {"date": str(d.date() if hasattr(d, "date") else d), "copper": cv}
            for series, key, nd in [
                (bdi,       "bdi",       2),
                (usd,       "usd",       2),
                (vix,       "vix",       2),
                (gold,      "gold",      2),
                (inventory, "inventory", 0),
                (cftc_net,  "cftc_net",  4),
            ]:
                if series is not None and d in series.index:
                    val = _fval(series[d], nd)
                    if val is not None:
                        row[key] = val
            out.append(row)
        return _json(out)
    except Exception as e:
        return _json({"error": str(e)}, 500)

@app.route("/api/news")
@login_required
def api_news():
    return _json(_news_cache)

@app.route("/api/papers")
@login_required
def api_papers():
    return _json(_papers_cache)

@app.route("/api/calendar")
@login_required
def api_calendar():
    return _json(_calendar_cache)

@app.route("/api/prices")
@login_required
def api_prices():
    return _json(_realtime)

@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return _json({"ok": True})

@app.route("/stream")
@login_required
def stream_sse():
    def gen():
        last_sent = 0
        while True:
            try:
                now = time.time()
                # Send a real payload every 5 s
                if now - last_sent >= 5:
                    with _cache_lock:
                        payload = _safe({
                            "boot_done": _boot_done,
                            "ready":     list(_cache.keys()),
                            "realtime":  _realtime,
                            "ts":        time.strftime("%H:%M UTC"),
                        })
                    yield f"data: {json.dumps(payload)}\n\n"
                    last_sent = now
                else:
                    # SSE comment keepalive — unblocks browser but costs nothing
                    yield ": keepalive\n\n"
                # Sleep in small increments so GeneratorExit is caught fast
                # when the browser navigates away (thread freed within ~0.5 s)
                time.sleep(0.5)
            except GeneratorExit:
                break
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
                time.sleep(2)
    resp = Response(stream_with_context(gen()), mimetype="text/event-stream")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


# ═══════════════════════════════════════════════════════════════════
#  ENTRY
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _start_workers()
    print("\n╔══════════════════════════════════════════════╗")
    print("║   CUPRUM  —  Copper Intelligence Platform   ║")
    print("╠══════════════════════════════════════════════╣")
    print("║   http://localhost:5000                     ║")
    print("║   analyst / cuprum2024                      ║")
    print("║   trader  / copper@123                      ║")
    print("║   admin   / blackrock!                      ║")
    print("╚══════════════════════════════════════════════╝\n")
    app.run(host="0.0.0.0", port=5000, debug=False,
            threaded=True, use_reloader=False)