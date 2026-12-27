import glob
import numpy as np
import pandas as pd

TZ_NY = "America/New_York"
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

def to_1h(df):
    return df.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()

def eval_159(df_5m, spread_pts, tp_r=2.0):
    h1 = to_1h(df_5m)
    trades = []
    last_exit_ts = pd.Timestamp.min.tz_localize(TZ_NY)

    for day, g in h1.groupby(h1.index.date):
        # Velas clave en hora NY: 01:00, 05:00 y 09:00
        by_hr = {ts.hour: row for ts, row in g.iterrows()}
        if 1 not in by_hr or 5 not in by_hr:
            continue

        c1 = by_hr[1]
        c5 = by_hr[5]
        c9 = by_hr.get(9)

        # Bias 1->5: barrido/cierre respecto al rango de 01:00
        if c5["Close"] > c1["High"] or (c5["Low"] < c1["Low"] and c5["Close"] > c1["Low"]):
            bias = "LONG"
            ref_sl = min(c1["Low"], c5["Low"])
        elif c5["Close"] < c1["Low"] or (c5["High"] > c1["High"] and c5["Close"] < c1["High"]):
            bias = "SHORT"
            ref_sl = max(c1["High"], c5["High"])
        else:
            continue

        # Ventanas de ejecución dentro de 07:00-12:00 (post-5AM y post-9AM)
        windows = [
            (pd.Timestamp(f"{day} 07:00:00", tz=TZ_NY), pd.Timestamp(f"{day} 09:00:00", tz=TZ_NY), bias),
        ]
        if c9 is not None:
            # Filtro 9AM: si barre el extremo opuesto y cierra a favor del bias, dispara en 09:00-12:00
            if bias == "LONG" and c9["Close"] >= c5["Low"]:
                windows.append((pd.Timestamp(f"{day} 09:00:00", tz=TZ_NY), pd.Timestamp(f"{day} 12:00:00", tz=TZ_NY), "LONG"))
            elif bias == "SHORT" and c9["Close"] <= c5["High"]:
                windows.append((pd.Timestamp(f"{day} 09:00:00", tz=TZ_NY), pd.Timestamp(f"{day} 12:00:00", tz=TZ_NY), "SHORT"))

        day_trades = 0
        for t_start, t_end, side in windows[:MAX_TRADES_DAY]:
            win = df_5m[(df_5m.index >= t_start) & (df_5m.index < t_end)]
            if win.empty or win.index[0] <= last_exit_ts:
                continue

            opens = win["Open"].to_numpy()
            highs = win["High"].to_numpy()
            lows = win["Low"].to_numpy()
            closes = win["Close"].to_numpy()

            if side == "LONG":
                entry = opens[0] + spread_pts * 0.5
                sl = min(ref_sl, lows[0] - spread_pts * 0.5)
                if sl >= entry:
                    sl = entry - max(spread_pts * 2.0, (highs[0] - lows[0]) * 0.5)
                risk = entry - sl
                tp = entry + tp_r * risk
            else:
                entry = opens[0] - spread_pts * 0.5
                sl = max(ref_sl, highs[0] + spread_pts * 0.5)
                if sl <= entry:
                    sl = entry + max(spread_pts * 2.0, (highs[0] - lows[0]) * 0.5)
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
        r = eval_159(df, cfg["spread"], tp_r=TP_R)
        if r is None:
            print(f"{sym}: sin trades")
            continue
        print(
            f"{sym} [1/5/9]: Trades={r['trades']} | Win%={r['win_pct']:.2f}% | "
            f"Exp={r['exp_r']:.3f}R | Total={r['total_r']:.2f}R | MaxDD={r['max_dd']:.2f}R"
        )
