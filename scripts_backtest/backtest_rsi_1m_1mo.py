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
    "month_sessions": 21,          # ~1 mes hábil de mercado
    "bars_per_session": 390,       # 09:30-16:00 ET en 1m
    "start_price": 27850.0,
    "rsi_period": 14,
    "rsi_buy_touch": 30.0,
    "rsi_sell_touch": 70.0,
    "atr_period": 14,
    "sl_atr_mult": 1.2,
    "rr": 2.0,
    "spreads_to_test": [2.0, 3.0, 4.0],
    "cooldown_bars": 3,
    "report_json": "backtest_rsi_1m_1mo.json",
}

def load_local_csv(paths):
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            cols = {c.lower(): c for c in df.columns}
            req = ["open", "high", "low", "close"]
            if all(k in cols for k in req):
                out = pd.DataFrame({
                    "open": pd.to_numeric(df[cols["open"]], errors="coerce"),
                    "high": pd.to_numeric(df[cols["high"]], errors="coerce"),
                    "low": pd.to_numeric(df[cols["low"]], errors="coerce"),
                    "close": pd.to_numeric(df[cols["close"]], errors="coerce"),
                }).dropna().reset_index(drop=True)
                if len(out) >= 1000:
                    return out, f"local_csv:{os.path.basename(p)}"
    return None, None

def fetch_yahoo_1m_ref(symbol: str):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range=5d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = payload["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({
            "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
        }).dropna().reset_index(drop=True)
        return df if len(df) >= 200 else None
    except Exception:
        return None

def make_synthetic_month_1m(sessions: int, bars_per_session: int, start_price: float, ref_df=None, seed: int = 2026):
    rng = np.random.default_rng(seed)
    total_bars = sessions * bars_per_session

    if ref_df is not None:
        rets = ref_df["close"].pct_change().dropna().to_numpy()
        base_vol = float(np.std(rets)) if len(rets) > 50 else 0.00022
    else:
        base_vol = 0.00022

    closes = [start_price]
    for i in range(1, total_bars):
        day_idx = i // bars_per_session
        regime = day_idx % 4
        # Alterna días tendenciales, de rango y de expansión para estresar RSI 30/70
        if regime == 0:
            drift = 0.00008
            vol_mult = 1.15
        elif regime == 1:
            drift = -0.00008
            vol_mult = 1.15
        elif regime == 2:
            drift = 0.0
            vol_mult = 0.75
        else:
            drift = 0.00014 if (day_idx % 8 == 3) else -0.00014
            vol_mult = 1.35

        step = drift + rng.normal(0.0, base_vol * vol_mult)
        closes.append(max(100.0, closes[-1] * (1.0 + step)))

    c = np.array(closes)
    o = np.roll(c, 1); o[0] = c[0]
    wick = np.abs(rng.normal(start_price * base_vol * 0.65, start_price * base_vol * 0.30, size=total_bars))
    return pd.DataFrame({
        "open": o,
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

def backtest(df: pd.DataFrame, cfg: dict, spread: float):
    trades, pos, cooldown = [], None, 0
    for i in range(1, len(df)):
        sig, bar = df.iloc[i - 1], df.iloc[i]
        if pos is not None:
            exit_price, reason = None, None
            if pos["side"] == "BUY":
                if bar["low"] <= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif bar["high"] >= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            else:
                if bar["high"] >= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif bar["low"] <= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            if exit_price is not None:
                raw = (exit_price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - exit_price)
                trades.append({"net_points": raw - spread, "reason": reason})
                pos, cooldown = None, cfg["cooldown_bars"]
            continue
        if cooldown > 0:
            cooldown -= 1; continue
        atr = float(sig["atr"])
        if pd.isna(sig["rsi"]) or pd.isna(atr) or atr <= 0:
            continue
        if sig["rsi"] <= cfg["rsi_buy_touch"]:
            side = "BUY"
        elif sig["rsi"] >= cfg["rsi_sell_touch"]:
            side = "SELL"
        else:
            continue
        risk = atr * cfg["sl_atr_mult"]
        reward = risk * cfg["rr"]
        entry = float(bar["open"])
        pos = {
            "side": side, "entry": entry,
            "sl": entry - risk if side == "BUY" else entry + risk,
            "tp": entry + reward if side == "BUY" else entry - reward,
        }
    return pd.DataFrame(trades)

if __name__ == "__main__":
    raw, source = load_local_csv(CONFIG["csv_candidates"])
    if raw is None:
        ref = fetch_yahoo_1m_ref(CONFIG["symbol"])
        raw = make_synthetic_month_1m(
            CONFIG["month_sessions"], CONFIG["bars_per_session"], CONFIG["start_price"], ref_df=ref
        )
        source = "synthetic_1m_1mo_ref_yahoo5d" if ref is not None else "synthetic_1m_1mo"

    df = raw.copy()
    df["rsi"] = calc_rsi(df["close"], CONFIG["rsi_period"])
    df["atr"] = calc_atr(df, CONFIG["atr_period"])
    df = df.dropna().reset_index(drop=True)

    runs = []
    for sp in CONFIG["spreads_to_test"]:
        tdf = backtest(df, CONFIG, sp)
        row = {"spread_points": sp, "trades": int(len(tdf)), "win_rate_pct": None, "net_points": 0.0, "profit_factor": None, "max_drawdown_pts": 0.0}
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
        runs.append(row)

    out = {"strategy": "rsi_30_70_1m_no_ema_no_be", "source": source, "bars": int(len(df)), "runs": runs}
    with open(CONFIG["report_json"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
