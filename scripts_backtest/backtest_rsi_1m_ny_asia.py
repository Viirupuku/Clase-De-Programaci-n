import json
import os
import urllib.request
import numpy as np
import pandas as pd

CONFIG = {
    "symbol": "%5ENDX",
    "csv_candidates": [
        os.path.expanduser("~/proyectos/data/ndx_1m.csv"),
        os.path.expanduser("~/proyectos/data/ustecm_1m.csv"),
    ],
    "month_sessions": 21,
    "bars_per_day_1m": 1440,
    "start_price": 27850.0,
    "rsi_period": 14,
    "rsi_buy_touch": 30.0,
    "rsi_sell_touch": 70.0,
    "atr_period": 14,
    "sl_atr_mult": 1.2,
    "rr": 2.0,
    "spread_points": 2.0,
    "cooldown_bars": 3,
    "report_json": "backtest_rsi_1m_ny_asia.json",
}

def load_local_csv(paths):
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            cols = {c.lower(): c for c in df.columns}
            if all(k in cols for k in ["open", "high", "low", "close"]):
                tcol = cols.get("time") or cols.get("datetime") or cols.get("timestamp")
                out = pd.DataFrame({
                    "open": pd.to_numeric(df[cols["open"]], errors="coerce"),
                    "high": pd.to_numeric(df[cols["high"]], errors="coerce"),
                    "low": pd.to_numeric(df[cols["low"]], errors="coerce"),
                    "close": pd.to_numeric(df[cols["close"]], errors="coerce"),
                })
                if tcol:
                    ts = pd.to_datetime(df[tcol], errors="coerce")
                    if getattr(ts.dt, "tz", None) is None:
                        out["time"] = ts.dt.tz_localize("America/New_York")
                    else:
                        out["time"] = ts.dt.tz_convert("America/New_York")
                out = out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
                if len(out) >= 1000:
                    return out, f"local_csv:{os.path.basename(p)}"
    return None, None

def fetch_yahoo_1m_ref(symbol: str):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range=5d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        q = payload["chart"]["result"][0]["indicators"]["quote"][0]
        df = pd.DataFrame({
            "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
        }).dropna().reset_index(drop=True)
        return df if len(df) >= 200 else None
    except Exception:
        return None

def make_synthetic_month_ny_asia(sessions: int, start_price: float, ref_df=None, seed: int = 2026):
    rng = np.random.default_rng(seed)
    total_bars = sessions * CONFIG["bars_per_day_1m"]
    times = pd.date_range("2026-11-23 00:00", periods=total_bars, freq="1min", tz="America/New_York")

    if ref_df is not None:
        rets = ref_df["close"].pct_change().dropna().to_numpy()
        base_vol = float(np.std(rets)) if len(rets) > 50 else 0.00020
    else:
        base_vol = 0.00020

    closes = [start_price]
    for i in range(1, total_bars):
        mins = times[i].hour * 60 + times[i].minute
        day_idx = i // CONFIG["bars_per_day_1m"]
        regime = day_idx % 4

        if 570 <= mins < 960:          # NY (09:30 - 16:00)
            vol_mult = 1.25 if regime in (0, 1, 3) else 0.85
            drift = 0.00009 if regime == 0 else (-0.00009 if regime == 1 else 0.0)
        elif mins >= 1140 or mins < 180: # Asia (19:00 - 03:00)
            vol_mult = 0.65
            drift = 0.00002 if regime == 0 else (-0.00002 if regime == 1 else 0.0)
        else:                          # Londres / resto
            vol_mult = 0.90
            drift = 0.0

        step = drift + rng.normal(0.0, base_vol * vol_mult)
        closes.append(max(100.0, closes[-1] * (1.0 + step)))

    c = np.array(closes)
    o = np.roll(c, 1); o[0] = c[0]
    wick = np.abs(rng.normal(start_price * base_vol * 0.60, start_price * base_vol * 0.25, size=total_bars))
    return pd.DataFrame({
        "time": times, "open": o,
        "high": np.maximum(o, c) + wick,
        "low": np.minimum(o, c) - wick,
        "close": c,
    })

def calc_rsi(s: pd.Series, p: int) -> pd.Series:
    d = s.diff()
    ag = d.clip(lower=0.0).ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    al = (-d.clip(upper=0.0)).ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + ag / al.replace(0, np.nan)))

def calc_atr(df: pd.DataFrame, p: int) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / p, min_periods=p, adjust=False).mean()

def session_label(ts):
    mins = ts.hour * 60 + ts.minute
    if 570 <= mins < 960:
        return "NY"
    if mins >= 1140 or mins < 180:
        return "ASIA"
    return "OTHER"

def backtest_session(df: pd.DataFrame, target_session: str, cfg: dict):
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    rsis = df["rsi"].to_numpy()
    atrs = df["atr"].to_numpy()
    sess = df["session"].to_numpy()
    spread = cfg["spread_points"]
    buy_t, sell_t = cfg["rsi_buy_touch"], cfg["rsi_sell_touch"]
    sl_m, rr, cd_bars = cfg["sl_atr_mult"], cfg["rr"], cfg["cooldown_bars"]

    trades, pos, cooldown = [], None, 0
    for i in range(1, len(df)):
        hi, lo, op = highs[i], lows[i], opens[i]
        if pos is not None:
            exit_price, reason = None, None
            if pos["side"] == "BUY":
                if lo <= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif hi >= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            else:
                if hi >= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif lo <= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            if exit_price is not None:
                raw = (exit_price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - exit_price)
                trades.append({"net_points": raw - spread, "reason": reason})
                pos, cooldown = None, cd_bars
            continue

        if cooldown > 0:
            cooldown -= 1; continue
        if sess[i] != target_session:
            continue

        rsi_prev, atr_prev = rsis[i - 1], atrs[i - 1]
        if np.isnan(rsi_prev) or np.isnan(atr_prev) or atr_prev <= 0:
            continue
        if rsi_prev <= buy_t: side = "BUY"
        elif rsi_prev >= sell_t: side = "SELL"
        else: continue

        risk = atr_prev * sl_m
        reward = risk * rr
        pos = {
            "side": side, "entry": op,
            "sl": op - risk if side == "BUY" else op + risk,
            "tp": op + reward if side == "BUY" else op - reward,
        }
    return pd.DataFrame(trades)

if __name__ == "__main__":
    raw, source = load_local_csv(CONFIG["csv_candidates"])
    if raw is None:
        ref = fetch_yahoo_1m_ref(CONFIG["symbol"])
        raw = make_synthetic_month_ny_asia(CONFIG["month_sessions"], CONFIG["start_price"], ref_df=ref)
        source = "synthetic_1m_1mo_ref_yahoo5d" if ref is not None else "synthetic_1m_1mo"

    if "time" not in raw.columns:
        raw["time"] = pd.date_range("2026-11-23 00:00", periods=len(raw), freq="1min", tz="America/New_York")

    df = raw.copy()
    df["rsi"] = calc_rsi(df["close"], CONFIG["rsi_period"])
    df["atr"] = calc_atr(df, CONFIG["atr_period"])
    mins = df["time"].dt.hour.to_numpy() * 60 + df["time"].dt.minute.to_numpy()
    df["session"] = np.where((mins >= 570) & (mins < 960), "NY", np.where((mins >= 1140) | (mins < 180), "ASIA", "OTHER"))
    df = df.dropna().reset_index(drop=True)

    sessions_out = {}
    for s in ["NY", "ASIA"]:
        tdf = backtest_session(df, s, CONFIG)
        row = {"trades": int(len(tdf)), "win_rate_pct": None, "net_points": 0.0, "profit_factor": None, "max_drawdown_pts": 0.0}
        if not tdf.empty:
            pnl = tdf["net_points"]
            gw, gl = pnl[pnl > 0].sum(), abs(pnl[pnl < 0].sum())
            eq = pnl.cumsum()
            row.update({
                "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
                "net_points": round(float(pnl.sum()), 2),
                "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
                "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
            })
        sessions_out[s] = row

    out = {"strategy": "rsi_30_70_1m_no_ema_no_be", "source": source, "bars": int(len(df)), "sessions": sessions_out}
    with open(CONFIG["report_json"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
