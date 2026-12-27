import glob
import numpy as np
import pandas as pd

TZ_NY = "America/New_York"
RESAMPLE = "1h"   # Cambia a "4h" para probar CRT en 4 horas
TP_R = 2.0
MAX_TRADES_DAY = 2

ASSETS = {
    "US30":   {"glob": "/data/data/com.termux/files/home/datos_backtest/US30_*_5m.csv",   "spread": 2.0},
    "USTEC":  {"glob": "/data/data/com.termux/files/home/datos_backtest/USTEC*_5m.csv",  "spread": 1.5},
    "US500":  {"glob": "/data/data/com.termux/files/home/datos_backtest/US500_*_5m.csv",  "spread": 0.8},
    "XAUUSD": {"glob": "/data/data/com.termux/files/home/datos_backtest/XAUUSD_*_5m.csv", "spread": 0.35},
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

def to_htf(df, rule):
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    return df.resample(rule).agg(agg).dropna()

def eval_crt(df_5m, spread_pts, rule="1h", tp_r=2.0):
    htf = to_htf(df_5m, rule)
    h_o, h_h, h_l, h_c = htf["Open"].to_numpy(), htf["High"].to_numpy(), htf["Low"].to_numpy(), htf["Close"].to_numpy()
    h_idx = htf.index

    # Pre-indexar 5m por ventana de la vela 3 (HTF[i])
    trades = []
    current_day = None
    day_trades = 0
    last_exit_ts = pd.Timestamp.min.tz_localize(TZ_NY)

    for i in range(2, len(htf)):
        t_start = h_idx[i]
        if t_start.hour < 7 or t_start.hour >= 12:
            continue
        if t_start.date() != current_day:
            current_day = t_start.date()
            day_trades = 0
        if day_trades >= MAX_TRADES_DAY:
            continue

        # Vela 1 = i-2 (rango), Vela 2 = i-1 (cierre interno = reversión CRT)
        r_high, r_low = h_h[i - 2], h_l[i - 2]
        inside_close = (h_l[i - 1] <= r_high) and (h_h[i - 1] >= r_low) and (r_low <= h_c[i - 1] <= r_high)
        if not inside_close or r_high <= r_low:
            continue

        # Dirección según barrido en vela 2 o cierre previo
        if h_l[i - 1] < r_low and h_c[i - 1] > r_low:
            side = "LONG"
        elif h_h[i - 1] > r_high and h_c[i - 1] < r_high:
            side = "SHORT"
        else:
            continue

        t_end = t_start + pd.DateOffset(hours=1 if rule == "1h" else 4)
        win = df_5m[(df_5m.index >= t_start) & (df_5m.index < t_end)]
        if win.empty or win.index[0] <= last_exit_ts:
            continue

        opens, highs, lows, closes = win["Open"].to_numpy(), win["High"].to_numpy(), win["Low"].to_numpy(), win["Close"].to_numpy()
        if side == "LONG":
            entry = opens[0] + spread_pts * 0.5
            sl = min(r_low, h_l[i - 1]) - spread_pts * 0.5
            risk = entry - sl
            tp = entry + tp_r * risk
        else:
            entry = opens[0] - spread_pts * 0.5
            sl = max(r_high, h_h[i - 1]) + spread_pts * 0.5
            risk = sl - entry
            tp = entry - tp_r * risk

        if risk <= 0:
            continue

        outcome_r = None
        exit_ts = win.index[-1]
        for k in range(len(win)):
            if side == "LONG":
                if lows[k] <= sl:
                    outcome_r, exit_ts = -1.0, win.index[k]
                    break
                if highs[k] >= tp:
                    outcome_r, exit_ts = tp_r, win.index[k]
                    break
            else:
                if highs[k] >= sl:
                    outcome_r, exit_ts = -1.0, win.index[k]
                    break
                if lows[k] <= tp:
                    outcome_r, exit_ts = tp_r, win.index[k]
                    break

        if outcome_r is None:
            raw_move = (closes[-1] - entry) if side == "LONG" else (entry - closes[-1])
            outcome_r = raw_move / risk

        trades.append(outcome_r)
        day_trades += 1
        last_exit_ts = exit_ts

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
            print(f"{sym}: sin CSV")
            continue
        r = eval_crt(df, cfg["spread"], rule=RESAMPLE, tp_r=TP_R)
        if r is None:
            print(f"{sym}: sin trades")
            continue
        print(
            f"{sym} [CRT {RESAMPLE}]: Trades={r['trades']} | Win%={r['win_pct']:.2f}% | "
            f"Exp={r['exp_r']:.3f}R | Total={r['total_r']:.2f}R | MaxDD={r['max_dd']:.2f}R"
        )
