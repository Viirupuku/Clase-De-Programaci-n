import glob, os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/datos_backtest"))
ny_tz = ZoneInfo("America/New_York")

# Ajusta sl_pts y slip según los puntos/dólares que uses en tu MT5
PARAMS = {
    "US30":   {"sl_pts": 30.0, "slip": 1.0},
    "XAUUSD": {"sl_pts": 2.5,  "slip": 0.1},
}

def load_sym(sym):
    files = sorted(glob.glob(os.path.join(DATA_DIR, f"{sym}_*_5m.csv")))
    if not files:
        print(f"[AVISO] No encontré {sym}_*_5m.csv en {DATA_DIR}")
        return None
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
    return pd.concat(dfs, ignore_index=True)

def run_spread(sub_df, sym, label, rr, sl_pts, slip, use_spread=True, max_stops=2):
    trades, spreads_used = [], []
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
        "sym": sym, "scope": label, "rr": rr,
        "spread": "REAL" if use_spread else "NO",
        "avg_sp": round(float(np.mean(spreads_used)) if spreads_used else 0.0, 3),
        "n": len(trades), "wr%": round(wr, 1),
        "net_R": round(float(arr.sum()), 2),
        "dd_R": round(dd, 2),
        "ratio": round(float(arr.sum()) / dd, 1) if dd > 0 else 0.0,
    }

rows = []
for sym, cfg in PARAMS.items():
    data = load_sym(sym)
    if data is None:
        continue
    print(f"\n--- Cobertura {sym} ---")
    print(data.groupby("year")["dt_utc"].agg(["count", "min", "max"]).to_string())
    no_2025 = data[data["year"] != 2025]
    for rr in [2.0, 3.0]:
        for use_sp in [False, True]:
            rows.append(run_spread(data, sym, "2020-2026", rr, cfg["sl_pts"], cfg["slip"], use_sp))
            rows.append(run_spread(no_2025, sym, "sin_2025", rr, cfg["sl_pts"], cfg["slip"], use_sp))

print("\n=== RESULTADOS US30 Y XAUUSD (close_break, m2=False) ===")
print(pd.DataFrame(rows).to_string(index=False))
