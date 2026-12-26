import json
import urllib.request
import numpy as np
import pandas as pd

CONFIG = {
    "symbol": "%5EDJI",
    "interval": "15m",
    "ranges": ["3mo", "2mo", "1mo"],
    "synthetic_bars": 1200,
    "synthetic_start_price": 43800.0,
    "ema_trend": 200,
    "atr_period": 14,
    "or_bars": 2,
    "ny_start_hour_et": 9,
    "ny_start_min_et": 30,
    "session_end_hour_et": 15,
    "session_end_min_et": 45,
    "sl_atr_mult": 1.2,
    "tp_atr_mult": 2.4,
    "spread_points": 3.0,
    "max_trades_per_day": 1,
    "report_json": "backtest_us30_orb_audit.json",
}

def fetch_yahoo_best_range(symbol: str, interval: str, ranges: list[str]):
    for rng in ranges:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval={interval}&range={rng}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload["chart"]["result"][0]
            ts = res["timestamp"]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({
                "time": pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York"),
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "close": q["close"],
            }).dropna().sort_values("time").reset_index(drop=True)
            if len(df) >= 250:
                return df, f"yahoo_v8:{symbol}:{rng}"
        except Exception as exc:
            print(f"[Aviso] {symbol} range={rng} falló ({exc}).")
    return None, "synthetic"

def make_synthetic(bars: int, start_price: float, seed: int = 77) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-09-15 09:30", periods=bars, freq="15min", tz="America/New_York")
    closes = [start_price]
    for i in range(1, bars):
        drift = 2.5 if (i % 40) < 12 else (-1.5 if (i % 40) < 20 else 0.0)
        closes.append(max(1000.0, closes[-1] + drift + rng.normal(0.0, 28.0)))
    c = np.array(closes)
    o = np.roll(c, 1); o[0] = c[0]
    w = np.abs(rng.normal(18.0, 8.0, size=bars))
    return pd.DataFrame({
        "time": times, "open": o, "high": np.maximum(o, c) + w,
        "low": np.minimum(o, c) - w, "close": c,
    })

def calc_atr(df: pd.DataFrame, p: int) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / p, min_periods=p, adjust=False).mean()

def backtest_orb(df: pd.DataFrame, cfg: dict):
    out = df.copy()
    out["ema200"] = out["close"].ewm(span=cfg["ema_trend"], adjust=False).mean()
    out["atr"] = calc_atr(out, cfg["atr_period"])
    out["day"] = out["time"].dt.date
    out["mins"] = out["time"].dt.hour * 60 + out["time"].dt.minute

    start_m = cfg["ny_start_hour_et"] * 60 + cfg["ny_start_min_et"]
    end_m = cfg["session_end_hour_et"] * 60 + cfg["session_end_min_et"]

    trades, rejections = [], {}
    reject = lambda r: rejections.__setitem__(r, rejections.get(r, 0) + 1)

    for day, g in out.groupby("day", sort=True):
        g = g.reset_index(drop=True)
        or_slice = g[(g["mins"] >= start_m) & (g["mins"] < start_m + cfg["or_bars"] * 15)]
        if len(or_slice) < cfg["or_bars"]:
            reject("SHORT_OR_WINDOW"); continue

        or_high, or_low = float(or_slice["high"].max()), float(or_slice["low"].min())
        pos, day_trades = None, 0

        for i in range(len(g)):
            bar = g.iloc[i]
            if bar["mins"] < start_m + cfg["or_bars"] * 15:
                continue

            if pos is not None:
                exit_price, reason = None, None
                if bar["mins"] >= end_m:
                    exit_price, reason = float(bar["close"]), "EOD"
                elif pos["side"] == "BUY":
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
                        "day": str(day),
                        "side": pos["side"],
                        "net_points": raw - cfg["spread_points"],
                        "reason": reason,
                    })
                    pos = None
                    day_trades += 1
                    if day_trades >= cfg["max_trades_per_day"]:
                        break
                continue

            if pd.isna(bar["ema200"]) or pd.isna(bar["atr"]):
                continue

            if bar["close"] > or_high:
                if bar["close"] <= bar["ema200"]:
                    reject("BELOW_EMA200"); continue
                side = "BUY"
            elif bar["close"] < or_low:
                if bar["close"] >= bar["ema200"]:
                    reject("ABOVE_EMA200"); continue
                side = "SELL"
            else:
                continue

            entry = float(bar["close"])
            atr = float(bar["atr"])
            pos = {
                "side": side,
                "entry": entry,
                "sl": entry - atr * cfg["sl_atr_mult"] if side == "BUY" else entry + atr * cfg["sl_atr_mult"],
                "tp": entry + atr * cfg["tp_atr_mult"] if side == "BUY" else entry - atr * cfg["tp_atr_mult"],
            }

    return pd.DataFrame(trades), rejections

if __name__ == "__main__":
    raw, source = fetch_yahoo_best_range(CONFIG["symbol"], CONFIG["interval"], CONFIG["ranges"])
    if raw is None:
        raw = make_synthetic(CONFIG["synthetic_bars"], CONFIG["synthetic_start_price"])

    trades_df, rej = backtest_orb(raw, CONFIG)
    summary = {
        "strategy": "us30_orb_ema200_no_be",
        "source": source,
        "bars": int(len(raw)),
        "trades": int(len(trades_df)),
        "rejections": rej,
    }

    if not trades_df.empty:
        pnl = trades_df["net_points"]
        gw, gl = pnl[pnl > 0].sum(), abs(pnl[pnl < 0].sum())
        eq = pnl.cumsum()
        by_reason = {}
        for reason, grp in trades_df.groupby("reason"):
            by_reason[reason] = {
                "count": int(len(grp)),
                "net_points": round(float(grp["net_points"].sum()), 2),
            }
        pnl_no_eod = trades_df.loc[trades_df["reason"] != "EOD", "net_points"]
        gw_ne, gl_ne = pnl_no_eod[pnl_no_eod > 0].sum(), abs(pnl_no_eod[pnl_no_eod < 0].sum())

        summary.update({
            "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
            "net_points": round(float(pnl.sum()), 2),
            "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
            "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
            "by_reason": by_reason,
            "ex_eod_net_points": round(float(pnl_no_eod.sum()), 2),
            "ex_eod_pf": round(float(gw_ne / gl_ne), 2) if gl_ne > 0 else None,
        })

    with open(CONFIG["report_json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
