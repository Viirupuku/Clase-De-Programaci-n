import glob, os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/datos_backtest"))
ny_tz = ZoneInfo("America/New_York")

PARAMS = {
    "USTEC":  {"sl_pts": 15.0, "slip": 0.5, "rr": 3.0, "max_stops": 2},
    "US30":   {"sl_pts": 30.0, "slip": 1.0, "rr": 3.0, "max_stops": 2},
    "XAUUSD": {"sl_pts": 2.5,  "slip": 0.1, "rr": 3.0, "max_stops": 2},
}

def load_sym(sym):
    files = sorted(glob.glob(os.path.join(DATA_DIR, f"{sym}_*_5m.csv")))
    if not files:
        print(f"[AVISO] No encontre {sym}_*_5m.csv en {DATA_DIR}")
        return None
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["dt_utc"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["dt_utc"]).sort_values("dt_utc")
        dt_ny = df["dt_utc"].dt.tz_convert(ny_tz)
        df["dt_ny"] = dt_ny
        df["year"] = dt_ny.dt.year
        df["date_ny"] = dt_ny.dt.strftime("%Y-%m-%d")
        df["hm_ny"] = dt_ny.dt.strftime("%H:%M")
        # Dia de sesion Asia: desde 20:00 NY hasta 02:00 NY del dia siguiente
        asia_anchor = dt_ny - pd.Timedelta(hours=20)
        df["asia_session_date"] = asia_anchor.dt.strftime("%Y-%m-%d")
        df["asia_year"] = asia_anchor.dt.year
        df["Spread"] = pd.to_numeric(df["Spread"], errors="coerce").fillna(0.0)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def run_session(data, sym, session_name, cfg, exclude_2025=False):
    rr = cfg["rr"]
    sl_pts = cfg["sl_pts"]
    slip = cfg["slip"]
    max_stops = cfg["max_stops"]
    trades, spreads_used = [], []

    if session_name == "NY_0930":
        sub = data[data["year"] != 2025] if exclude_2025 else data
        group_col = "date_ny"
        or_cond = lambda g: (g["hm_ny"] >= "09:30") & (g["hm_ny"] < "09:35")
        run_cond = lambda g: (g["hm_ny"] >= "09:30") & (g["hm_ny"] <= "16:00")
    else:
        # Asia: 20:00 NY a 02:00 NY (6 horas de sesion asiatica)
        sub = data[data["asia_year"] != 2025] if exclude_2025 else data
        group_col = "asia_session_date"
        or_cond = lambda g: (g["hm_ny"] >= "20:00") & (g["hm_ny"] < "20:05")
        run_cond = lambda g: (g["hm_ny"] >= "20:00") | (g["hm_ny"] <= "02:00")

    for _, g in sub.groupby(group_col):
        or_bars = g[or_cond(g)]
        if or_bars.empty:
            continue
        hi = float(or_bars["High"].max())
        lo = float(or_bars["Low"].min())

        stops = 0
        m1_done = False
        pos = None

        for _, r in g[run_cond(g)].iterrows():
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
                    cost = sp + slip
                    spreads_used.append(sp)
                    entry = (hi + cost) if sig == 1 else (lo - cost)
                    sl = entry - sl_pts if sig == 1 else entry + sl_pts
                    tp = entry + sl_pts * rr if sig == 1 else entry - sl_pts * rr
                    risk_r = 1.0 + (cost / sl_pts)
                    pos = (sig, sl, tp, risk_r)
                    continue

    arr = np.array(trades, dtype=float) if trades else np.array([0.0])
    eq = np.cumsum(arr)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    wr = float((arr > 0).sum() / max(1, (arr != 0).sum()) * 100)
    net = float(arr.sum())
    return {
        "sym": sym,
        "sesion": session_name,
        "tramo": "sin_2025" if exclude_2025 else "2020-2026",
        "avg_sp": round(float(np.mean(spreads_used)) if spreads_used else 0.0, 3),
        "n": len(trades),
        "wr%": round(wr, 1),
        "net_R": round(net, 2),
        "dd_R": round(dd, 2),
        "ratio": round(net / dd, 1) if dd > 0 else 0.0,
    }

rows = []
for sym, cfg in PARAMS.items():
    data = load_sym(sym)
    if data is None:
        continue
    for ses in ["NY_0930", "ASIA_2000"]:
        for ex25 in [False, True]:
            rows.append(run_session(data, sym, ses, cfg, exclude_2025=ex25))

df_res = pd.DataFrame(rows)
print("\n=== COMPARATIVA SESION NY (09:30) VS ASIA (20:00 NY) — RR 1:3 SPREAD REAL ===")
print(df_res.to_string(index=False))
