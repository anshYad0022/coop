"""utils/helpers.py — shared utility functions for CUPRUM."""
from __future__ import annotations
import math
from datetime import datetime
from typing import Any, Optional


def fmt_price(value: Optional[float], decimals: int = 4, prefix: str = "") -> str:
    """Format a float as a price string, or return '—' if None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{prefix}{value:,.{decimals}f}"


def fmt_pct(value: Optional[float], decimals: int = 1) -> str:
    """Format a fraction (0-1) as a percentage string."""
    if value is None:
        return "—"
    return f"{value * 100:.{decimals}f}%"


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Safely cast to float; return default on failure."""
    try:
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def utc_now_str(fmt: str = "%Y-%m-%d %H:%M UTC") -> str:
    """Return current UTC timestamp as a formatted string."""
    return datetime.utcnow().strftime(fmt)


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value between lo and hi."""
    return max(lo, min(hi, value))