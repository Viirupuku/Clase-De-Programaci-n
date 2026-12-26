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
    "ema_fast": 20,
    "ema_mid": 50,
    "ema_trend": 200,
    "atr_period": 14,
    "sl_atr_mult": 1.2,
    "tp_atr_mult": 2.4,         # RR 1:2, modo NO_BE
    "spreads_to_test": [2.0, 3.0, 4.0],
    "cooldown_bars": 3,
    "report_json": "backtest_ema_1m_ndx.json",
}

def load_local_csv(paths):
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            cols = {c.lower(): c for c in df.columns}
            if all(k in cols for k in ["open", "high", "low", "close"]):
                out = pd.DataFrame({
                    "open": pd.to_numeric(df[cols["open"]], errors="coerce"),
                    "high": pd.to_numeric(df[cols["high"]], errors="coerce"),
                    "low": pd.to_numeric(df[cols["low"]], errors="coerce"),
                    "close": pd.to_numeric(df[cols["close"]], errors="coerce"),
                }).dropna().reset_index(drop=True)
                if len(out) >= 500:
                    return out, f"local_csv:{os.path.basename(p)}"
    return None, None

def fetch_yahoo_1m(symbol: str):
    for rng in ["5d", "1d"]:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range={rng}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            q = payload["chart"]["result"][0]["indicators"]["quote"][0]
            df = pd.DataFrame({
                "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
            }).dropna().reset_index(drop=True)
            if len(df) >= 300:
                return df, f"yahoo_v8:{symbol}:1m:{rng}"
        except Exception as exc:
            print(f"[Aviso] {symbol} 1m range={rng} falló ({exc}).")
    return None, "none"

def calc_atr(df: pd.DataFrame, p: int) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / p, min_periods=p, adjust=False).mean()

def backtest_ema_pullback(df: pd.DataFrame, cfg: dict, spread: float):
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    ema20 = df["ema20"].to_numpy()
    ema50 = df["ema50"].to_numpy()
    ema200 = df["ema200"].to_numpy()
    atrs = df["atr"].to_numpy()

    sl_m, tp_m, cd_bars = cfg["sl_atr_mult"], cfg["tp_atr_mult"], cfg["cooldown_bars"]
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
            cooldown -= 1
            continue

        atr = atrs[i - 1]
        if np.isnan(atr) or atr <= 0:
            continue

        # Pullback a EMA 20 con alineación EMA 50 y filtro EMA 200
        buy_sig = (
            ema20[i - 1] > ema50[i - 1]
            and ema50[i - 1] > ema200[i - 1]
            and lows[i - 1] <= ema20[i - 1]
            and closes[i - 1] > ema20[i - 1]
        )
        sell_sig = (
            ema20[i - 1] < ema50[i - 1]
            and ema50[i - 1] < ema200[i - 1]
            and highs[i - 1] >= ema20[i - 1]
            and closes[i - 1] < ema20[i - 1]
        )

        if not (buy_sig or sell_sig):
            continue

        side = "BUY" if buy_sig else "SELL"
        risk = atr * sl_m
        reward = atr * tp_m
        pos = {
            "side": side,
            "entry": op,
            "sl": op - risk if side == "BUY" else op + risk,
            "tp": op + reward if side == "BUY" else op - reward,
        }

    return pd.DataFrame(trades)

if __name__ == "__main__":
    raw, source = load_local_csv(CONFIG["csv_candidates"])
    if raw is None:
        raw, source = fetch_yahoo_1m(CONFIG["symbol"])
    if raw is None:
        raise SystemExit("Sin datos 1m disponibles (ni CSV local ni Yahoo v8).")

    df = raw.copy()
    df["ema20"] = df["close"].ewm(span=CONFIG["ema_fast"], adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=CONFIG["ema_mid"], adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=CONFIG["ema_trend"], adjust=False).mean()
    df["atr"] = calc_atr(df, CONFIG["atr_period"])
    df = df.dropna().reset_index(drop=True)

    runs = []
    for sp in CONFIG["spreads_to_test"]:
        tdf = backtest_ema_pullback(df, CONFIG, sp)
        row = {
            "spread_points": sp, "trades": int(len(tdf)),
            "win_rate_pct": None, "net_points": 0.0,
            "profit_factor": None, "max_drawdown_pts": 0.0,
        }
        if not tdf.empty:
            pnl = tdf["net_points"]
            gw, gl = pnl[pnl > 0].sum(), abs(pnl[pnl < 0].sum())
            eq = pnl.cumsum()
            row.update({
                "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
                "net_points": round(float(pnl.sum()), 2),
                "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
                "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
                "exits": tdf["reason"].value_counts().to_dict(),
            })
        runs.append(row)

    out = {
        "strategy": "ema20_50_200_pullback_1m_no_be",
        "source": source,
        "bars": int(len(df)),
        "runs": runs,
    }
    with open(CONFIG["report_json"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
