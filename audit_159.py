import glob
import numpy as np
import pandas as pd

TZ_NY = "America/New_York"
TP_R = 2.0
MAX_TRADES_DAY = 2

ASSETS = {
    "USTEC":  {"glob": "/data/data/com.termux/files/home/datos_backtest/USTEC*_5m.csv",  "spread": 1.5},
    "US30":   {"glob": "/data/data/com.termux/files/home/datos_backtest/US30_*_5m.csv",   "spread": 2.0},
    "XAUUSD": {"glob": "/data/data/com.termux/files/home/datos_backtest/XAUUSD_*_5m.csv", "spread": 0.35},
    "US500":  {"glob": "/data/data/com.termux/files/home/datos_backtest/US500_*_5m.csv",  "spread": 0.8},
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

def eval_159_audit(df_5m, spread_pts, tp_r=2.0):
    h1 = to_1h(df_5m)
    rows = []
    fallback_sl_count = 0
    last_exit_ts = pd.Timestamp.min.tz_localize(TZ_NY)

    for day, g in h1.groupby(h1.index.date):
        by_hr = {ts.hour: row for ts, row in g.iterrows()}
        if 1 not in by_hr or 5 not in by_hr:
            continue

        c1 = by_hr[1]
        c5 = by_hr[5]
        c9 = by_hr.get(9)

        if c5["Close"] > c1["High"] or (c5["Low"] < c1["Low"] and c5["Close"] > c1["Low"]):
            bias = "LONG"
            ref_sl = min(c1["Low"], c5["Low"])
        elif c5["Close"] < c1["Low"] or (c5["High"] > c1["High"] and c5["Close"] < c1["High"]):
            bias = "SHORT"
            ref_sl = max(c1["High"], c5["High"])
        else:
            continue

        windows = [
            (pd.Timestamp(f"{day} 07:00:00", tz=TZ_NY), pd.Timestamp(f"{day} 09:00:00", tz=TZ_NY), bias),
        ]
        if c9 is not None:
            if bias == "LONG" and c9["Close"] >= c5["Low"]:
                windows.append((pd.Timestamp(f"{day} 09:00:00", tz=TZ_NY), pd.Timestamp(f"{day} 12:00:00", tz=TZ_NY), "LONG"))
            elif bias == "SHORT" and c9["Close"] <= c5["High"]:
                windows.append((pd.Timestamp(f"{day} 09:00:00", tz=TZ_NY), pd.Timestamp(f"{day} 12:00:00", tz=TZ_NY), "SHORT"))

        for t_start, t_end, side in windows[:MAX_TRADES_DAY]:
            win = df_5m[(df_5m.index >= t_start) & (df_5m.index < t_end)]
            if win.empty or win.index[0] <= last_exit_ts:
                continue

            opens = win["Open"].to_numpy()
            highs = win["High"].to_numpy()
            lows = win["Low"].to_numpy()
            closes = win["Close"].to_numpy()

            used_fallback = False
            if side == "LONG":
                entry = opens[0] + spread_pts * 0.5
                sl = min(ref_sl, lows[0] - spread_pts * 0.5)
                if sl >= entry:
                    sl = entry - max(spread_pts * 2.0, (highs[0] - lows[0]) * 0.5)
                    used_fallback = True
                risk = entry - sl
                tp = entry + tp_r * risk
            else:
                entry = opens[0] - spread_pts * 0.5
                sl = max(ref_sl, highs[0] + spread_pts * 0.5)
                if sl <= entry:
                    sl = entry + max(spread_pts * 2.0, (highs[0] - lows[0]) * 0.5)
                    used_fallback = True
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

            if used_fallback:
                fallback_sl_count += 1
            rows.append({"year": t_start.year, "r": outcome_r, "fb": used_fallback})
            last_exit_ts = exit_ts

    res = pd.DataFrame(rows)
    return res, fallback_sl_count

def metrics(s):
    cum = s.cumsum()
    return len(s), (s > 0).mean() * 100, s.mean(), cum.iloc[-1], (cum - cum.cummax()).min()

if __name__ == "__main__":
    for sym, cfg in ASSETS.items():
        df = load_symbol(cfg["glob"])
        if df is None:
            print(f"{sym}: sin CSV")
            continue
        res, fb_cnt = eval_159_audit(df, cfg["spread"], tp_r=TP_R)
        n, wr, exp_r, tot_r, dd = metrics(res["r"])
        fb_pct = fb_cnt / max(n, 1) * 100
        print(f"\n=== {sym} | N={n} | Win%={wr:.2f}% | Exp={exp_r:.3f}R | Total={tot_r:.2f}R | MaxDD={dd:.2f}R | SL_fallback={fb_cnt} ({fb_pct:.1f}%) ===")

        for mult in (1.0, 2.0, 3.0):
            r_m, _ = eval_159_audit(df, cfg["spread"] * mult, tp_r=TP_R)
            _, _, exp_m, tot_m, dd_m = metrics(r_m["r"])
            print(f"  Stress {mult:.0f}x spread: Exp={exp_m:.3f}R | Total={tot_m:.2f}R | MaxDD={dd_m:.2f}R")

        by_y = res.groupby("year")["r"].agg(n="count", exp="mean", tot="sum")
        for yr, row in by_y.iterrows():
            print(f"  {yr}: N={int(row['n']):3d} | Exp={row['exp']:+.3f}R | Total={row['tot']:+.2f}R")
