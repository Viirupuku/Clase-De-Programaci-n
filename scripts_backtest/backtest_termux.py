import json
import urllib.request
import numpy as np
import pandas as pd

BASE_CONFIG = {
    "csv_path": "",
    "yf_chart_symbol": "%5ENDX",
    "synthetic_bars": 1200,
    "synthetic_start_price": 27850.0,
    "ema_fast": 3,
    "ema_slow": 20,
    "ema_mid": 50,
    "ema_trend": 200,
    "rsi_period": 14,
    "rsi_ema_fast": 3,
    "rsi_ema_slow": 20,
    "rsi_bias": 50.0,
    "rsi_overbought_block": 82.0,
    "rsi_oversold_block": 18.0,
    "atr_period": 14,
    "slope_lookback": 3,
    "min_slope_atr": 0.08,
    "use_vwap": True,
    "max_vwap_dist_atr": 2.0,
    "spread_points": 2.0,
    "sl_atr_mult": 1.5,
    "tp_atr_mult": 2.5,
    "close_on_reverse_cross": True,
}

TIMEFRAMES = [
    {"label": "15m", "interval": "15m", "range": "1mo", "freq": "15min", "bars": 1200},
    {"label": "1h",  "interval": "1h",  "range": "3mo", "freq": "1h",    "bars": 1200},
]

def fetch_yahoo_chart_json(symbol: str, interval: str, rng: str):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval={interval}&range={rng}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        result = payload["chart"]["result"][0]
        ts = result["timestamp"]
        q = result["indicators"]["quote"][0]
        df = pd.DataFrame({
            "time": pd.to_datetime(ts, unit="s"),
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "tick_volume": q.get("volume") or [1.0] * len(ts),
        })
        df["tick_volume"] = pd.Series(df["tick_volume"]).fillna(1.0).replace(0, 1.0)
        return df.dropna(subset=["open", "high", "low", "close"]).sort_values("time").reset_index(drop=True)
    except Exception as exc:
        print(f"[Aviso] Descarga HTTP {interval} no disponible ({exc}). Usando sintético.")
        return None

def make_synthetic(bars: int, start_price: float, freq: str, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-09-01 00:00:00", periods=bars, freq=freq)
    closes = [start_price]
    scale = 2.0 if freq == "1h" else 1.0
    for i in range(1, bars):
        regime = (i // 180) % 3
        if regime == 0:
            drift, vol = -0.8 * scale, 17.0 * scale
        elif regime == 1:
            drift, vol = 0.0, 8.5 * scale
        else:
            drift, vol = 1.0 * scale, 19.0 * scale
        closes.append(max(100.0, closes[-1] + drift + rng.normal(0.0, vol)))
    close_arr = np.array(closes)
    open_arr = np.roll(close_arr, 1)
    open_arr[0] = close_arr[0]
    wick = np.abs(rng.normal(11.0 * scale, 5.0 * scale, size=bars))
    return pd.DataFrame({
        "time": times,
        "open": open_arr,
        "high": np.maximum(open_arr, close_arr) + wick,
        "low": np.minimum(open_arr, close_arr) - wick,
        "close": close_arr,
        "tick_volume": rng.integers(80, 700, size=bars).astype(float),
    })

def calc_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))

def calc_atr(df: pd.DataFrame, period: int) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

def calc_vwap_daily(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].replace(0, 1.0)
    day = df["time"].dt.date
    return (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()

def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=cfg["ema_fast"], adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=cfg["ema_slow"], adjust=False).mean()
    out["ema_mid"] = out["close"].ewm(span=cfg["ema_mid"], adjust=False).mean()
    out["ema_trend"] = out["close"].ewm(span=cfg["ema_trend"], adjust=False).mean()

    out["rsi"] = calc_rsi(out["close"], cfg["rsi_period"])
    out["rsi_fast"] = out["rsi"].ewm(span=cfg["rsi_ema_fast"], adjust=False).mean()
    out["rsi_slow"] = out["rsi"].ewm(span=cfg["rsi_ema_slow"], adjust=False).mean()

    out["atr"] = calc_atr(out, cfg["atr_period"])
    k = cfg["slope_lookback"]
    out["ema20_slope_norm"] = (out["ema_slow"] - out["ema_slow"].shift(k)).abs() / out["atr"]

    out["vwap"] = calc_vwap_daily(out)
    out["vwap_dist_atr"] = (out["close"] - out["vwap"]).abs() / out["atr"]

    out["cross_up"] = (out["ema_fast"] > out["ema_slow"]) & (out["ema_fast"].shift(1) <= out["ema_slow"].shift(1))
    out["cross_dn"] = (out["ema_fast"] < out["ema_slow"]) & (out["ema_fast"].shift(1) >= out["ema_slow"].shift(1))
    return out.dropna().reset_index(drop=True)

def backtest(df: pd.DataFrame, cfg: dict):
    trades, rejections, pos = [], {}, None
    reject = lambda r: rejections.__setitem__(r, rejections.get(r, 0) + 1)

    for i in range(1, len(df)):
        sig, bar = df.iloc[i - 1], df.iloc[i]

        if pos is not None:
            exit_price, reason = None, None
            if pos["side"] == "BUY":
                if bar["low"] <= pos["sl"]:
                    exit_price, reason = pos["sl"], "SL"
                elif bar["high"] >= pos["tp"]:
                    exit_price, reason = pos["tp"], "TP"
                elif cfg["close_on_reverse_cross"] and sig["cross_dn"]:
                    exit_price, reason = bar["open"], "REV_CROSS"
            else:
                if bar["high"] >= pos["sl"]:
                    exit_price, reason = pos["sl"], "SL"
                elif bar["low"] <= pos["tp"]:
                    exit_price, reason = pos["tp"], "TP"
                elif cfg["close_on_reverse_cross"] and sig["cross_up"]:
                    exit_price, reason = bar["open"], "REV_CROSS"

            if exit_price is not None:
                raw = (exit_price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - exit_price)
                trades.append({"side": pos["side"], "net_points": raw - cfg["spread_points"], "reason": reason})
                pos = None
                continue

        if pos is None and (sig["cross_up"] or sig["cross_dn"]):
            side = "BUY" if sig["cross_up"] else "SELL"
            if sig["ema20_slope_norm"] < cfg["min_slope_atr"]:
                reject("LOW_SLOPE_EMA20"); continue
            if side == "BUY":
                if not (sig["rsi_fast"] > sig["rsi_slow"] and sig["rsi"] > cfg["rsi_bias"]):
                    reject("RSI_NOT_ALIGNED"); continue
                if sig["rsi"] >= cfg["rsi_overbought_block"]:
                    reject("RSI_EXTREME_82"); continue
            else:
                if not (sig["rsi_fast"] < sig["rsi_slow"] and sig["rsi"] < cfg["rsi_bias"]):
                    reject("RSI_NOT_ALIGNED"); continue
                if sig["rsi"] <= cfg["rsi_oversold_block"]:
                    reject("RSI_EXTREME_18"); continue
            if cfg["use_vwap"]:
                if side == "BUY" and sig["close"] < sig["vwap"]:
                    reject("BELOW_VWAP"); continue
                if side == "SELL" and sig["close"] > sig["vwap"]:
                    reject("ABOVE_VWAP"); continue
                if sig["vwap_dist_atr"] > cfg["max_vwap_dist_atr"]:
                    reject("VWAP_OVEREXTENDED"); continue

            entry = float(bar["open"])
            atr = float(sig["atr"])
            pos = {
                "side": side,
                "entry": entry,
                "sl": entry - atr * cfg["sl_atr_mult"] if side == "BUY" else entry + atr * cfg["sl_atr_mult"],
                "tp": entry + atr * cfg["tp_atr_mult"] if side == "BUY" else entry - atr * cfg["tp_atr_mult"],
            }

    return pd.DataFrame(trades), rejections

def run_tf(tf: dict, cfg: dict) -> dict:
    raw = fetch_yahoo_chart_json(cfg["yf_chart_symbol"], tf["interval"], tf["range"])
    if raw is not None and len(raw) >= 250:
        source = f"yahoo_v8:{cfg['yf_chart_symbol']}({tf['interval']})"
    else:
        raw = make_synthetic(tf["bars"], cfg["synthetic_start_price"], tf["freq"])
        source = f"synthetic({tf['label']})"

    df = prepare(raw, cfg)
    trades_df, rej = backtest(df, cfg)

    res = {
        "tf": tf["label"],
        "source": source,
        "bars": int(len(df)),
        "trades": int(len(trades_df)),
        "win_rate_pct": None,
        "net_points": 0.0,
        "profit_factor": None,
        "max_drawdown_pts": 0.0,
        "rejections": rej,
    }
    if not trades_df.empty:
        pnl = trades_df["net_points"]
        gw = pnl[pnl > 0].sum()
        gl = abs(pnl[pnl < 0].sum())
        eq = pnl.cumsum()
        res.update({
            "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
            "net_points": round(float(pnl.sum()), 2),
            "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
            "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
        })
    return res

if __name__ == "__main__":
    results = [run_tf(tf, BASE_CONFIG) for tf in TIMEFRAMES]
    report = {"comparison": results}
    with open("backtest_compare_15m_1h.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"{'TF':<4} {'Bars':<5} {'Trades':<6} {'WR%':<7} {'PF':<6} {'NetPts':<9} {'MaxDD':<9}")
    for r in results:
        print(
            f"{r['tf']:<4} {r['bars']:<5} {r['trades']:<6} "
            f"{str(r['win_rate_pct']):<7} {str(r['profit_factor']):<6} "
            f"{r['net_points']:<9} {r['max_drawdown_pts']:<9}"
        )
    print("\nGuardado en backtest_compare_15m_1h.json")
