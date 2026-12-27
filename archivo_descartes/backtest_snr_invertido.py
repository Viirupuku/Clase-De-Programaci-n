import glob
import numpy as np
import pandas as pd

TZ_NY = "America/New_York"
ASSETS = {
    "US30":   {"glob": "/data/data/com.termux/files/home/datos_backtest/US30_*_5m.csv",   "spread": 2.0,  "tp_r": 2.0},
    "USTECH": {"glob": "/data/data/com.termux/files/home/datos_backtest/USTECH_*_5m.csv", "spread": 1.5,  "tp_r": 2.0},
    "US500":  {"glob": "/data/data/com.termux/files/home/datos_backtest/US500_*_5m.csv",  "spread": 0.8,  "tp_r": 2.0},
    "XAUUSD": {"glob": "/data/data/com.termux/files/home/datos_backtest/XAUUSD_*_5m.csv", "spread": 0.35, "tp_r": 2.0},
}

def load_symbol(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f)
        col = "Timestamp" if "Timestamp" in df.columns else df.columns[0]
        ts = pd.to_datetime(df[col], utc=True, errors="coerce")
        df = df.assign(ts=ts).dropna(subset=["ts"]).set_index("ts").sort_index()
        df.index = df.index.tz_convert(TZ_NY)
        frames.append(df[["Open", "High", "Low", "Close"]])
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="first")]

def eval_mode(df, spread_pts, tp_r, mode="invert", lookback=12, max_trades_day=2):
    prev_high = df["High"].shift(1).rolling(lookback).max()
    prev_low = df["Low"].shift(1).rolling(lookback).min()

    sweep_low = (df["Low"] < prev_low) & (df["Close"] > prev_low) & (df["Close"] > df["Open"])
    sweep_high = (df["High"] > prev_high) & (df["Close"] < prev_high) & (df["Close"] < df["Open"])

    idx = df.index
    highs, lows, closes = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    sweeps_l = sweep_low.fillna(False).to_numpy()
    sweeps_h = sweep_high.fillna(False).to_numpy()
    ref_lows, ref_highs = prev_low.to_numpy(), prev_high.to_numpy()

    trades = []
    current_day = None
    day_trades = 0
    in_trade_until = -1

    for i in range(lookback + 1, len(df) - 1):
        t = idx[i]
        if t.hour < 7 or t.hour >= 12 or i <= in_trade_until:
            continue
        if t.date() != current_day:
            current_day = t.date()
            day_trades = 0
        if day_trades >= max_trades_day:
            continue

        side = None
        if sweeps_l[i] and not np.isnan(ref_lows[i]):
            side = "SHORT" if mode == "invert" else "LONG"
        elif sweeps_h[i] and not np.isnan(ref_highs[i]):
            side = "LONG" if mode == "invert" else "SHORT"

        if side is None:
            continue

        if side == "LONG":
            entry = closes[i] + spread_pts * 0.5
            sl = lows[i] - spread_pts * 0.5
            risk = entry - sl
            tp = entry + tp_r * risk
        else:
            entry = closes[i] - spread_pts * 0.5
            sl = highs[i] + spread_pts * 0.5
            risk = sl - entry
            tp = entry - tp_r * risk

        if risk <= 0:
            continue

        outcome_r = None
        exit_i = min(i + 72, len(df) - 1)
        for j in range(i + 1, exit_i + 1):
            if side == "LONG":
                if lows[j] <= sl:
                    outcome_r, exit_i = -1.0, j
                    break
                if highs[j] >= tp:
                    outcome_r, exit_i = tp_r, j
                    break
            else:
                if highs[j] >= sl:
                    outcome_r, exit_i = -1.0, j
                    break
                if lows[j] <= tp:
                    outcome_r, exit_i = tp_r, j
                    break

        if outcome_r is None:
            raw_move = (closes[exit_i] - entry) if side == "LONG" else (entry - closes[exit_i])
            outcome_r = raw_move / risk

        trades.append(outcome_r)
        day_trades += 1
        in_trade_until = exit_i

    if not trades:
        return None
    s = pd.Series(trades)
    cum = s.cumsum()
    return {
        "trades": len(s),
        "win_pct": (s > 0).mean() * 100,
        "exp_r": s.mean(),
        "total_r": cum.iloc[-1],
        "max_dd": (cum - cum.cummax()).min(),
    }

if __name__ == "__main__":
    for sym, cfg in ASSETS.items():
        df = load_symbol(cfg["glob"])
        if df is None:
            print(f"{sym}: sin CSV en ~/datos_backtest")
            continue
        r = eval_mode(df, cfg["spread"], cfg["tp_r"], mode="invert")
        print(
            f"{sym} [INVERT]: Trades={r['trades']} | Win%={r['win_pct']:.2f}% | "
            f"Exp={r['exp_r']:.3f}R | Total={r['total_r']:.2f}R | MaxDD={r['max_dd']:.2f}R"
        )
