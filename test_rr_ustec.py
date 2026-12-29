import glob, os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/datos_backtest"))
files = sorted(glob.glob(os.path.join(DATA_DIR, "USTEC_*_5m.csv")))
if not files:
    raise FileNotFoundError(f"No encontré USTEC_*_5m.csv en {DATA_DIR}")

ny_tz = ZoneInfo("America/New_York")
dfs = []
for f in files:
    df = pd.read_csv(f)
    df["dt_utc"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["dt_utc"]).sort_values("dt_utc")
    dt_ny = df["dt_utc"].dt.tz_convert(ny_tz)
    df["year"] = dt_ny.dt.year
    df["date_ny"] = dt_ny.dt.strftime("%Y-%m-%d")
    df["hm_ny"] = dt_ny.dt.strftime("%H:%M")
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

def run_subset(sub_df, label, mode="close_break", use_m2=False, rr=2.0, sl_pts=15.0, slip=0.5, max_stops=2, inv_m1=False):
    trades = []
    for _, g in sub_df.groupby("date_ny"):
        or_bars = g[(g["hm_ny"] >= "09:30") & (g["hm_ny"] < "09:35")]
        if or_bars.empty:
            continue
        hi = float(or_bars["High"].max())
        lo = float(or_bars["Low"].min())

        stops = 0
        m1_done = False
        pos = None
        for _, r in g[g["hm_ny"] >= "09:30"].iterrows():
            o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
            if pos is not None:
                side, sl, tp = pos
                if (l <= sl) if side == 1 else (h >= sl):
                    trades.append(-1.0); stops += 1; pos = None
                    continue
                elif (h >= tp) if side == 1 else (l <= tp):
                    trades.append(rr); pos = None
                    continue
            if stops >= max_stops:
                break
            if not m1_done and not inv_m1:
                sig = (1 if (h > hi if mode == "intrabaro_break" else c > hi)
                       else (-1 if (l < lo if mode == "intrabaro_break" else c < lo) else 0))
                if sig:
                    m1_done = True
                    entry = (hi + slip) if sig == 1 else (lo - slip)
                    pos = (sig, entry - sl_pts if sig == 1 else entry + sl_pts,
                           entry + sl_pts * rr if sig == 1 else entry - sl_pts * rr)
                    continue
            if use_m2 and (inv_m1 or (m1_done and stops >= 1)):
                if c > hi and o <= hi:
                    entry = c + slip
                    pos = (1, entry - sl_pts, entry + sl_pts * rr)
                elif c < lo and o >= lo:
                    entry = c - slip
                    pos = (-1, entry + sl_pts, entry - sl_pts * rr)

    arr = np.array(trades, dtype=float) if trades else np.array([0.0])
    eq = np.cumsum(arr)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    wr = float((arr > 0).sum() / max(1, (arr != 0).sum()) * 100)
    return {
        "scope": label, "mode": mode, "m2": use_m2, "rr": rr, "n": len(trades),
        "wr%": round(wr, 1), "net_R": round(float(arr.sum()), 2), "dd_R": round(dd, 2),
        "ratio": round(float(arr.sum()) / dd, 1) if dd > 0 else 0.0,
    }

no_2025 = data[data["year"] != 2025]
rows = []
for rr in [2.0, 3.0]:
    for mode, m2 in [("close_break", False), ("intrabaro_break", True)]:
        rows.append(run_subset(data, "2020-2026_inc_2025", mode=mode, use_m2=m2, rr=rr))
        rows.append(run_subset(no_2025, "sin_2025", mode=mode, use_m2=m2, rr=rr))

print("=== COMPARATIVA RR 1:2 vs 1:3 ===")
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== DESGLOSE ANUAL close_break (RR 3.0) ===")
yr_rows = [run_subset(g, str(y), mode="close_break", use_m2=False, rr=3.0) for y, g in data.groupby("year")]
print(pd.DataFrame(yr_rows)[["scope", "n", "wr%", "net_R", "dd_R"]].to_string(index=False))
