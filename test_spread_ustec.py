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
    df["Spread"] = pd.to_numeric(df["Spread"], errors="coerce").fillna(0.0)
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

def run_spread(sub_df, label, rr=3.0, sl_pts=15.0, slip=0.5, use_spread=True, max_stops=2):
    trades = []
    spreads_used = []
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
            h, l, c, sp = float(r["High"]), float(r["Low"]), float(r["Close"]), float(r["Spread"])
            if pos is not None:
                side, sl, tp, risk_r = pos
                if (l <= sl) if side == 1 else (h >= sl):
                    trades.append(-risk_r); stops += 1; pos = None
                    continue
                elif (h >= tp) if side == 1 else (l <= tp):
                    trades.append(rr); pos = None
                    continue
            if stops >= max_stops:
                break
            if not m1_done:
                sig = 1 if c > hi else (-1 if c < lo else 0)
                if sig:
                    m1_done = True
                    cost = (sp if use_spread else 0.0) + slip
                    spreads_used.append(sp if use_spread else 0.0)
                    # En lugar de mover el SL, medimos el costo real en R sobre el SL fijo
                    entry = (hi + cost) if sig == 1 else (lo - cost)
                    sl = entry - sl_pts if sig == 1 else entry + sl_pts
                    tp = entry + sl_pts * rr if sig == 1 else entry - sl_pts * rr
                    risk_r = 1.0 + (cost / sl_pts) if use_spread else 1.0
                    pos = (sig, sl, tp, risk_r)
                    continue

    arr = np.array(trades, dtype=float) if trades else np.array([0.0])
    eq = np.cumsum(arr)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    wr = float((arr > 0).sum() / max(1, (arr != 0).sum()) * 100)
    return {
        "scope": label,
        "rr": rr,
        "spread": "REAL" if use_spread else "NO",
        "avg_sp": round(float(np.mean(spreads_used)) if spreads_used else 0.0, 3),
        "n": len(trades),
        "wr%": round(wr, 1),
        "net_R": round(float(arr.sum()), 2),
        "dd_R": round(dd, 2),
        "ratio": round(float(arr.sum()) / dd, 1) if dd > 0 else 0.0,
    }

no_2025 = data[data["year"] != 2025]
rows = []
for rr in [2.0, 3.0]:
    for use_sp in [False, True]:
        rows.append(run_spread(data, "2020-2026_inc_2025", rr=rr, use_spread=use_sp))
        rows.append(run_spread(no_2025, "sin_2025", rr=rr, use_spread=use_sp))

print("=== IMPACTO DEL SPREAD REAL (close_break, m2=False) ===")
print(pd.DataFrame(rows).to_string(index=False))
