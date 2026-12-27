import glob
import numpy as np
import pandas as pd

TZ_NY = "America/New_York"
TP_R = 2.0
MAX_TRADES_SESION = 2

ASSETS = {
    "USTEC":  {"glob": "/data/data/com.termux/files/home/datos_backtest/USTEC*_5m.csv",  "spread": 1.5},
    "US30":   {"glob": "/data/data/com.termux/files/home/datos_backtest/US30_*_5m.csv",   "spread": 2.0},
    "XAUUSD": {"glob": "/data/data/com.termux/files/home/datos_backtest/XAUUSD_*_5m.csv", "spread": 0.35},
    "US500":  {"glob": "/data/data/com.termux/files/home/datos_backtest/US500_*_5m.csv",  "spread": 0.8},
}

# Sesgo Asia: ancla 19:00 (dia previo) y 23:00 -> filtro 03:00 -> ventanas 01:00-03:00 y 03:00-06:00
HA, HB, HF = 19, 23, 3
I1, F1, I2, F2 = 1, 3, 3, 6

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

def run_window(df_5m, t_start, t_end, side, ref_sl, spread_pts, tp_r, last_exit_ts):
    win = df_5m[(df_5m.index >= t_start) & (df_5m.index < t_end)]
    if win.empty or win.index[0] <= last_exit_ts:
        return None, last_exit_ts, False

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
        return None, last_exit_ts, used_fallback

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

    return outcome_r, exit_ts, used_fallback

def eval_asia_audit(df_5m, h1, spread_pts, tp_r=2.0):
    h_map = {ts: row for ts, row in h1.iterrows()}
    rows = []
    fb_cnt = 0
    last_exit_ts = pd.Timestamp.min.tz_localize(TZ_NY)

    for ts_b, cb in h1[h1.index.hour == HB].iterrows():
        day = ts_b.date()
        ts_a = pd.Timestamp(day, tz=TZ_NY) - pd.Timedelta(days=1) + pd.Timedelta(hours=HA)
        ca = h_map.get(ts_a)
        if ca is None:
            continue

        if cb["Close"] > ca["High"] or (cb["Low"] < ca["Low"] and cb["Close"] > ca["Low"]):
            bias = "LONG"
            ref_sl = min(ca["Low"], cb["Low"])
        elif cb["Close"] < ca["Low"] or (cb["High"] > ca["High"] and cb["Close"] < ca["High"]):
            bias = "SHORT"
            ref_sl = max(ca["High"], cb["High"])
        else:
            continue

        d_exec = day + pd.Timedelta(days=1)
        windows = [(pd.Timestamp(d_exec, tz=TZ_NY) + pd.Timedelta(hours=I1),
                    pd.Timestamp(d_exec, tz=TZ_NY) + pd.Timedelta(hours=F1), bias)]

        ts_f = pd.Timestamp(d_exec, tz=TZ_NY) + pd.Timedelta(hours=HF)
        cf = h_map.get(ts_f)
        ok_f = cf is not None and (
            (bias == "LONG" and cf["Close"] >= cb["Low"]) or
            (bias == "SHORT" and cf["Close"] <= cb["High"])
        )
        if ok_f:
            windows.append((pd.Timestamp(d_exec, tz=TZ_NY) + pd.Timedelta(hours=I2),
                            pd.Timestamp(d_exec, tz=TZ_NY) + pd.Timedelta(hours=F2), bias))

        cnt = 0
        for s_ts, e_ts, side in windows:
            if cnt >= MAX_TRADES_SESION:
                break
            r, last_exit_ts, fb = run_window(df_5m, s_ts, e_ts, side, ref_sl, spread_pts, tp_r, last_exit_ts)
            if r is not None:
                if fb:
                    fb_cnt += 1
                rows.append({"year": s_ts.year, "r": r})
                cnt += 1

    return pd.DataFrame(rows), fb_cnt

def metrics(s):
    cum = s.cumsum()
    return len(s), (s > 0).mean() * 100, s.mean(), cum.iloc[-1], (cum - cum.cummax()).min()

if __name__ == "__main__":
    for sym, cfg in ASSETS.items():
        df = load_symbol(cfg["glob"])
        if df is None:
            print(f"{sym}: sin CSV")
            continue
        h1 = to_1h(df)
        res, fb_cnt = eval_asia_audit(df, h1, cfg["spread"], tp_r=TP_R)
        if res.empty:
            print(f"{sym}: sin trades")
            continue
        n, wr, exp_r, tot_r, dd = metrics(res["r"])
        print(f"\n=== {sym} [ASIA_01_06] | N={n} | Win%={wr:.2f}% | Exp={exp_r:+.3f}R | Total={tot_r:+.2f}R | MaxDD={dd:+.2f}R | SL_fallback={fb_cnt} ===")

        for mult in (1.0, 2.0, 3.0):
            r_m, _ = eval_asia_audit(df, h1, cfg["spread"] * mult, tp_r=TP_R)
            _, _, exp_m, tot_m, dd_m = metrics(r_m["r"])
            print(f"  Stress {mult:.0f}x spread: Exp={exp_m:+.3f}R | Total={tot_m:+.2f}R | MaxDD={dd_m:+.2f}R")

        by_y = res.groupby("year")["r"].agg(n="count", exp="mean", tot="sum")
        for yr, row in by_y.iterrows():
            print(f"  {yr}: N={int(row['n']):3d} | Exp={row['exp']:+.3f}R | Total={row['tot']:+.2f}R")
