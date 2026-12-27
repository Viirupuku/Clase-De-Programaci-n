import pandas as pd
import numpy as np

def aplicar_vwap_sesion(df: pd.DataFrame, atr_col: str = "atr14", max_atr_mult: float = 2.5) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("El índice del DataFrame debe ser DatetimeIndex.")

    ny_index = out.index.tz_convert("America/New_York") if out.index.tz is not None else out.index.tz_localize("UTC").tz_convert("America/New_York")
    out["fecha_ny"] = ny_index.date

    tp = (out["high"] + out["low"] + out["close"]) / 3.0
    pv = tp * out["volume"]
    vol_cum = out.groupby("fecha_ny")["volume"].cumsum().replace(0, np.nan)

    out["vwap"] = out.groupby("fecha_ny")["pv"].cumsum() / vol_cum if "pv" in out else pv.groupby(out["fecha_ny"]).cumsum() / vol_cum
    out["vwap_dist_atr"] = (out["close"] - out["vwap"]).abs() / out[atr_col].replace(0, np.nan)

    out["vwap_long_ok"] = (out["close"] > out["vwap"]) & (out["vwap_dist_atr"] <= max_atr_mult)
    out["vwap_short_ok"] = (out["close"] < out["vwap"]) & (out["vwap_dist_atr"] <= max_atr_mult)
    return out
