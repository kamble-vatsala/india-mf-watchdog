"""
Shared API Utilities:
  - Recursive RFC-Compliant JSON Sanitizer (converts NaN/Inf/NumPy/Pandas cleanly)
  - Square Matrix -> Plotly Heatmap JSON Formatter
  - Lightweight In-Memory TTL Cache (instant repeat clicks for read-only Lakehouse endpoints)
"""

from datetime import date, datetime
from functools import wraps
import math
import time
from typing import Any
import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    """Recursively converts Pandas/NumPy objects and non-finite floats (NaN/Inf) into strict JSON types."""
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        return [sanitize_for_json(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def matrix_df_to_heatmap(df: pd.DataFrame) -> dict:
    """Converts a labeled square matrix DataFrame (Correlation / Overlap) into a Plotly Heatmap payload."""
    if df is None or df.empty:
        return {"x": [], "y": [], "z": []}
    return {
        "x": [str(c) for c in df.columns],
        "y": [str(i) for i in df.index],
        "z": sanitize_for_json(df.to_numpy(dtype=np.float64)),
    }


def ttl_cache(ttl_seconds: int = 1800, maxsize: int = 128):
    """
    Lightweight thread-safe-friendly TTL cache for read-only DuckDB analytics & ML endpoints.
    Avoids recomputing identical queries when switching tabs in the dark-mode console.
    """
    def decorator(func):
        cache: dict[tuple, tuple[float, Any]] = {}

        @wraps(func)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()
            if key in cache:
                ts, val = cache[key]
                if now - ts < ttl_seconds:
                    return val
            result = func(*args, **kwargs)
            if len(cache) >= maxsize:
                # Evict oldest entry
                oldest_key = min(cache, key=lambda k: cache[k][0])
                cache.pop(oldest_key, None)
            cache[key] = (now, result)
            return result

        wrapper.clear_cache = cache.clear
        return wrapper

    return decorator