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

# (nombre, hora_a, hora_b, hora_filtro, h_ini_1, h_fin_1, h_ini_2, h_fin_2)
SESIONES = [
    ("ASIA_01_06",   19, 23,  3,  1,  3,  3,  6),
    ("LON_07_09",     1,  5,  7,  7,  9,  9,  9),
    ("NY_AM_07_12",   1,  5,  9,  7,  9,  9, 12),
    ("NY_PM_14_18",   9, 13, 16, 14, 16, 16, 18),
    ("CLOSE_20_24",  15, 19, 22, 20, 22, 22, 24),
]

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
        return None, last_exit_ts

    opens = win["Open"].to_numpy()
    highs = win["High"].to_numpy()
    lows = win["Low"].to_numpy()
    closes = win["Close"].to_numpy()

    if side == "LONG":
        entry = opens[0] + spread_pts * 0.5
        sl = min(ref_sl, lows[0] - spread_pts * 0.5)
        if sl >= entry:
            return None, last_exit_ts
        risk = entry - sl
        tp = entry + tp_r * risk
    else:
        entry = opens[0] - spread_pts * 0.5
        sl = max(ref_sl, highs[0] + spread_pts * 0.5)
        if sl <= entry:
            return None, last_exit_ts
        risk = sl - entry
        tp = entry - tp_r * risk

    if risk <= 0:
        return None, last_exit_ts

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

    return outcome_r, exit_ts

def eval_sesion(df_5m, h1, spread_pts, cfg_ses):
    nombre, ha, hb, hf, i1, f1, i2, f2 = cfg_ses
    h_map = {ts: row for ts, row in h1.iterrows()}
    trades = []
    last_exit_ts = pd.Timestamp.min.tz_localize(TZ_NY)

    # Iterar por cada hora hb como cierre de referencia del sesgo
    for ts_b, cb in h1[h1.index.hour == hb].iterrows():
        day = ts_b.date()
        if ha > hb:
            ts_a = pd.Timestamp(day, tz=TZ_NY) - pd.Timedelta(days=1) + pd.Timedelta(hours=ha)
        else:
            ts_a = pd.Timestamp(day, tz=TZ_NY) + pd.Timedelta(hours=ha)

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

        # Ventana 1
        d1 = day + pd.Timedelta(days=1) if i1 < hb else day
        t1_s = pd.Timestamp(d1, tz=TZ_NY) + pd.Timedelta(hours=i1)
        t1_e = pd.Timestamp(d1, tz=TZ_NY) + pd.Timedelta(hours=f1)
        windows = []
        if f1 > i1:
            windows.append((t1_s, t1_e, bias))

        # Ventana 2 (con filtro de vela intermedia si aplica)
        if f2 > i2:
            d2 = day + pd.Timedelta(days=1) if i2 < hb else day
            ts_f = pd.Timestamp(d2, tz=TZ_NY) + pd.Timedelta(hours=hf)
            cf = h_map.get(ts_f)
            ok_f = cf is not None and (
                (bias == "LONG" and cf["Close"] >= cb["Low"]) or
                (bias == "SHORT" and cf["Close"] <= cb["High"])
            )
            if ok_f:
                t2_s = pd.Timestamp(d2, tz=TZ_NY) + pd.Timedelta(hours=i2)
                t2_e = pd.Timestamp(d2, tz=TZ_NY) + pd.Timedelta(hours=f2)
                windows.append((t2_s, t2_e, bias))

        cnt = 0
        for s_ts, e_ts, side in windows:
            if cnt >= MAX_TRADES_SESION:
                break
            r, last_exit_ts = run_window(df_5m, s_ts, e_ts, side, ref_sl, spread_pts, TP_R, last_exit_ts)
            if r is not None:
                trades.append(r)
                cnt += 1

    if not trades:
        return None
    s = pd.Series(trades)
    cum = s.cumsum()
    return len(s), (s > 0).mean() * 100, s.mean(), cum.iloc[-1], (cum - cum.cummax()).min()

if __name__ == "__main__":
    for sym, cfg in ASSETS.items():
        df = load_symbol(cfg["glob"])
        if df is None:
            print(f"{sym}: sin CSV")
            continue
        h1 = to_1h(df)
        print(f"\n=== {sym} ===")
        for ses in SESIONES:
            res = eval_sesion(df, h1, cfg["spread"], ses)
            if res is None:
                print(f"  {ses[0]:12s}: sin trades")
                continue
            n, wr, exp_r, tot_r, dd = res
            print(f"  {ses[0]:12s}: N={n:4d} | Win%={wr:5.2f}% | Exp={exp_r:+.3f}R | Total={tot_r:+7.2f}R | MaxDD={dd:+7.2f}R")
