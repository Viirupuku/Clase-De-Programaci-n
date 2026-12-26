import json
import urllib.request
import numpy as np
import pandas as pd

BASE_CONFIG = {
    "interval": "15m",
    "range": "1mo",
    "synthetic_bars": 1200,
    "ema_fast": 3,
    "ema_slow": 20,
    "ema_mid": 50,
    "ema_trend": 200,
    "rsi_period": 14,
    "rsi_buy_min": 52.0,
    "rsi_sell_max": 48.0,
    "atr_period": 14,
    "slope_lookback": 3,
    "min_slope_atr": 0.05,
    "use_vwap": True,
    "max_vwap_dist_atr": 1.8,
    "sl_atr_mult": 1.2,
    "cooldown_bars": 3,
}

ASSETS = [
    {"name": "GOLD", "symbol": "GC=F",   "spread_points": 0.4, "start_price": 2650.0,  "seed": 99},
    {"name": "NDX",  "symbol": "%5ENDX", "spread_points": 2.0, "start_price": 27850.0, "seed": 42},
]

TP_GRID = [2.0, 2.4, 2.8, 3.2]

def fetch_yahoo(symbol: str, interval: str, rng: str):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval={interval}&range={rng}"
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
            "tick_volume": q.get("volume") or [1.0] * len(ts),
        })
        df["tick_volume"] = pd.Series(df["tick_volume"]).fillna(1.0).replace(0, 1.0)
        return df.dropna(subset=["open", "high", "low", "close"]).sort_values("time").reset_index(drop=True)
    except Exception as exc:
        print(f"[Aviso] {symbol} sin HTTP ({exc}). Usando sintético.")
        return None

def make_synthetic(bars: int, start_price: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-11-20 00:00:00", periods=bars, freq="15min")
    closes = [start_price]
    scale = start_price / 27850.0
    for i in range(1, bars):
        regime = (i // 180) % 3
        drift, vol = (-0.8, 17.0) if regime == 0 else ((0.0, 8.5) if regime == 1 else (1.0, 19.0))
        closes.append(max(1.0, closes[-1] + (drift + rng.normal(0.0, vol)) * scale))
    c = np.array(closes)
    o = np.roll(c, 1); o[0] = c[0]
    w = np.abs(rng.normal(11.0 * scale, 5.0 * scale, size=bars))
    return pd.DataFrame({
        "time": times, "open": o, "high": np.maximum(o, c) + w,
        "low": np.minimum(o, c) - w, "close": c,
        "tick_volume": rng.integers(80, 700, size=bars).astype(float),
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

def calc_vwap_daily(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].replace(0, 1.0)
    day = df["time"].dt.date
    return (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()

def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    out["ema3"] = out["close"].ewm(span=cfg["ema_fast"], adjust=False).mean()
    out["ema20"] = out["close"].ewm(span=cfg["ema_slow"], adjust=False).mean()
    out["ema50"] = out["close"].ewm(span=cfg["ema_mid"], adjust=False).mean()
    out["ema200"] = out["close"].ewm(span=cfg["ema_trend"], adjust=False).mean()
    out["rsi"] = calc_rsi(out["close"], cfg["rsi_period"])
    out["atr"] = calc_atr(out, cfg["atr_period"])
    k = cfg["slope_lookback"]
    out["slope20_norm"] = (out["ema20"] - out["ema20"].shift(k)).abs() / out["atr"]
    out["vwap"] = calc_vwap_daily(out)
    out["vwap_dist_atr"] = (out["close"] - out["vwap"]).abs() / out["atr"]
    out["pullback_buy"] = (out["low"] <= out["ema20"]) & (out["close"] > out["ema20"]) & (out["ema3"] >= out["ema20"])
    out["pullback_sell"] = (out["high"] >= out["ema20"]) & (out["close"] < out["ema20"]) & (out["ema3"] <= out["ema20"])
    return out.dropna().reset_index(drop=True)

def backtest(df: pd.DataFrame, cfg: dict, spread: float, tp_mult: float):
    trades, pos = [], None
    cooldown = 0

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
                trades.append({"side": pos["side"], "net_points": raw - spread, "reason": reason})
                pos = None
                cooldown = cfg["cooldown_bars"]
                continue

        if cooldown > 0:
            cooldown -= 1
            continue

        if pos is None and (sig["pullback_buy"] or sig["pullback_sell"]):
            side = "BUY" if sig["pullback_buy"] else "SELL"
            if sig["slope20_norm"] < cfg["min_slope_atr"]:
                continue
            if side == "BUY":
                if not (sig["ema50"] > sig["ema200"] and sig["close"] > sig["ema50"]):
                    continue
                if sig["rsi"] < cfg["rsi_buy_min"]:
                    continue
                if cfg["use_vwap"] and sig["close"] < sig["vwap"]:
                    continue
            else:
                if not (sig["ema50"] < sig["ema200"] and sig["close"] < sig["ema50"]):
                    continue
                if sig["rsi"] > cfg["rsi_sell_max"]:
                    continue
                if cfg["use_vwap"] and sig["close"] > sig["vwap"]:
                    continue
            if cfg["use_vwap"] and sig["vwap_dist_atr"] > cfg["max_vwap_dist_atr"]:
                continue

            entry = float(bar["open"])
            atr = float(sig["atr"])
            pos = {
                "side": side,
                "entry": entry,
                "sl": entry - atr * cfg["sl_atr_mult"] if side == "BUY" else entry + atr * cfg["sl_atr_mult"],
                "tp": entry + atr * tp_mult if side == "BUY" else entry - atr * tp_mult,
            }

    return pd.DataFrame(trades)

if __name__ == "__main__":
    results = []
    for asset in ASSETS:
        raw = fetch_yahoo(asset["symbol"], BASE_CONFIG["interval"], BASE_CONFIG["range"])
        source = f"yahoo_v8:{asset['symbol']}" if (raw is not None and len(raw) >= 250) else "synthetic"
        if source == "synthetic":
            raw = make_synthetic(BASE_CONFIG["synthetic_bars"], asset["start_price"], asset["seed"])
        df = prepare(raw, BASE_CONFIG)

        for tp in TP_GRID:
            trades_df = backtest(df, BASE_CONFIG, asset["spread_points"], tp)
            row = {
                "asset": asset["name"], "tp_atr": tp, "trades": int(len(trades_df)),
                "win_rate_pct": None, "net_points": 0.0, "profit_factor": None,
                "max_drawdown_pts": 0.0, "exits": {},
            }
            if not trades_df.empty:
                pnl = trades_df["net_points"]
                gw, gl = pnl[pnl > 0].sum(), abs(pnl[pnl < 0].sum())
                eq = pnl.cumsum()
                row.update({
                    "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
                    "net_points": round(float(pnl.sum()), 2),
                    "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
                    "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
                    "exits": trades_df["reason"].value_counts().to_dict(),
                })
            results.append(row)

    with open("backtest_tp_grid.json", "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)

    print(f"{'Asset':<5} {'TP':<4} {'Trades':<6} {'WR%':<7} {'PF':<6} {'NetPts':<9} {'MaxDD':<9} {'Exits'}")
    for r in results:
        print(
            f"{r['asset']:<5} {r['tp_atr']:<4} {r['trades']:<6} "
            f"{str(r['win_rate_pct']):<7} {str(r['profit_factor']):<6} "
            f"{r['net_points']:<9} {r['max_drawdown_pts']:<9} {r['exits']}"
        )
