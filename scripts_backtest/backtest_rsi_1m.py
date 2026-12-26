import json
import urllib.request
import numpy as np
import pandas as pd

CONFIG = {
    "symbol": "%5ENDX",           # Prueba "GC=F" o "%5EDJI" según disponibilidad en 1m
    "interval": "1m",
    "ranges": ["5d", "1d"],
    "synthetic_bars": 1800,
    "synthetic_start_price": 27850.0,
    "ema_fast": 20,
    "ema_slow": 50,
    "rsi_period": 14,
    "rsi_buy_touch": 30.0,
    "rsi_sell_touch": 70.0,
    "atr_period": 14,
    "sl_atr_mult": 1.2,
    "base_rr": 2.0,
    "extended_rr": 3.0,         # Se usa si EMA20/EMA50 mantienen tendencia firme
    "strong_spread_atr": 0.45,
    "spread_points": 2.0,
    "cooldown_bars": 3,
    "report_json": "backtest_rsi_1m.json",
}

def fetch_yahoo_1m(symbol: str, ranges: list[str]):
    for rng in ranges:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range={rng}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload["chart"]["result"][0]
            ts = res["timestamp"]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({
                "time": pd.to_datetime(ts, unit="s"),
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "close": q["close"],
            }).dropna().sort_values("time").reset_index(drop=True)
            if len(df) >= 260:
                return df, f"yahoo_v8:{symbol}:1m:{rng}"
        except Exception as exc:
            print(f"[Aviso] {symbol} 1m range={rng} falló ({exc}).")
    return None, "synthetic_1m"

def make_synthetic_1m(bars: int, start_price: float, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-12-15 09:30:00", periods=bars, freq="1min")
    closes = [start_price]
    for i in range(1, bars):
        cycle = (i // 240) % 3
        drift = 1.6 if cycle == 0 else (-1.6 if cycle == 1 else 0.0)
        closes.append(max(100.0, closes[-1] + drift + rng.normal(0.0, 5.5)))
    c = np.array(closes)
    o = np.roll(c, 1); o[0] = c[0]
    w = np.abs(rng.normal(3.2, 1.5, size=bars))
    return pd.DataFrame({
        "time": times, "open": o, "high": np.maximum(o, c) + w,
        "low": np.minimum(o, c) - w, "close": c,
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

def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["close"].ewm(span=cfg["ema_fast"], adjust=False).mean()
    out["ema50"] = out["close"].ewm(span=cfg["ema_slow"], adjust=False).mean()
    out["rsi"] = calc_rsi(out["close"], cfg["rsi_period"])
    out["atr"] = calc_atr(out, cfg["atr_period"])
    out["ema_spread_atr"] = (out["ema20"] - out["ema50"]).abs() / out["atr"]
    return out.dropna().reset_index(drop=True)

def backtest(df: pd.DataFrame, cfg: dict):
    trades, rejections, pos = [], {}, None
    cooldown = 0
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
            else:
                if bar["high"] >= pos["sl"]:
                    exit_price, reason = pos["sl"], "SL"
                elif bar["low"] <= pos["tp"]:
                    exit_price, reason = pos["tp"], "TP"

            if exit_price is not None:
                raw = (exit_price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - exit_price)
                trades.append({
                    "side": pos["side"],
                    "rr": pos["rr"],
                    "net_points": raw - cfg["spread_points"],
                    "reason": reason,
                })
                pos = None
                cooldown = cfg["cooldown_bars"]
                continue

        if cooldown > 0:
            cooldown -= 1
            continue

        touch_buy = sig["rsi"] <= cfg["rsi_buy_touch"]
        touch_sell = sig["rsi"] >= cfg["rsi_sell_touch"]
        if not (touch_buy or touch_sell):
            continue

        if touch_buy:
            if False:
                reject("BUY_TREND_NOT_ALIGNED"); continue
            side = "BUY"
            trend_ok = (sig["ema20"] > sig["ema20_prev"]) and (sig["ema50"] > sig["ema50_prev"])
        else:
            if False:
                reject("SELL_TREND_NOT_ALIGNED"); continue
            side = "SELL"
            trend_ok = (sig["ema20"] < sig["ema20_prev"]) and (sig["ema50"] < sig["ema50_prev"])

        atr = float(sig["atr"])
        if atr <= 0:
            continue

        risk_dist = atr * cfg["sl_atr_mult"]
        strong_trend = trend_ok and (sig["ema_spread_atr"] >= cfg["strong_spread_atr"])
        rr = cfg["extended_rr"] if strong_trend else cfg["base_rr"]
        reward_dist = risk_dist * rr

        entry = float(bar["open"])
        pos = {
            "side": side,
            "entry": entry,
            "sl": entry - risk_dist if side == "BUY" else entry + risk_dist,
            "tp": entry + reward_dist if side == "BUY" else entry - reward_dist,
            "rr": rr,
        }

    return pd.DataFrame(trades), rejections

if __name__ == "__main__":
    raw, source = fetch_yahoo_1m(CONFIG["symbol"], CONFIG["ranges"])
    if raw is None:
        raw = make_synthetic_1m(CONFIG["synthetic_bars"], CONFIG["synthetic_start_price"])

    df = prepare(raw, CONFIG)
    df["ema20_prev"] = df["ema20"].shift(5)
    df["ema50_prev"] = df["ema50"].shift(5)
    df = df.dropna().reset_index(drop=True)

    trades_df, rej = backtest(df, CONFIG)
    summary = {
        "strategy": "rsi_30_70_ema20_50_rr_1_2_plus_no_be",
        "source": source,
        "bars": int(len(df)),
        "trades": int(len(trades_df)),
        "rejections": rej,
    }

    if not trades_df.empty:
        pnl = trades_df["net_points"]
        gw, gl = pnl[pnl > 0].sum(), abs(pnl[pnl < 0].sum())
        eq = pnl.cumsum()
        summary.update({
            "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
            "net_points": round(float(pnl.sum()), 2),
            "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
            "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
            "exits": trades_df["reason"].value_counts().to_dict(),
            "rr_used": trades_df["rr"].value_counts().to_dict(),
        })

    with open(CONFIG["report_json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
