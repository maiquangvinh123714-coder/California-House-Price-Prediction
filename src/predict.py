"""Hàm dự đoán dùng chung cho API và Streamlit."""
import json
import joblib
import numpy as np
import pandas as pd
from src.data import ROOT

_cache = {}


def _load():
    if not _cache:
        _cache["model"] = joblib.load(ROOT / "models" / "house_model.joblib")
        _cache["q"] = json.loads((ROOT / "models" / "metrics.json").read_text())["interval_log_q90"]
    return _cache["model"], _cache["q"]


def predict_price(house: dict) -> dict:
    """Trả giá dự đoán (USD) và khoảng dự đoán 90%."""
    model, q = _load()
    p = float(model.predict(pd.DataFrame([house]))[0])
    return {"predicted_price": round(p, 0),
            "interval_90_low": round(p * np.exp(-q), 0),
            "interval_90_high": round(p * np.exp(q), 0)}
