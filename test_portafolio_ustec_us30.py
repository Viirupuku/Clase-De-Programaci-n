import glob, os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/datos_backtest"))
ny_tz = ZoneInfo("America/New_York")

PARAMS = {
    "USTEC": {"sl_pts": 15.0, "slip": 0.5, "rr": 3.0, "max_stops": 2},
    "US30":  {"sl_pts": 30.0, "slip": 1.0, "rr": 3.0, "max_stops": 2},
}

def load_sym(sym):
    files = sorted(glob.glob(os.path.join(DATA_DIR, f"{sym}_*_5m.csv")))
    if not files:
        raise FileNotFoundError(f"No encontre {sym}_*_5m.csv en {DATA_DIR}")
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

def daily_r_series(data, cfg):
    rr = cfg["rr"]
    sl_pts = cfg["sl_pts"]
    slip = cfg["slip"]
    max_stops = cfg["max_stops"]
    records = []

    for date_ny, g in data.groupby("date_ny"):
        or_bars = g[(g["hm_ny"] >= "09:30") & (g["hm_ny"] < "09:35")]
        if or_bars.empty:
            continue
        hi = float(or_bars["High"].max())
        lo = float(or_bars["Low"].min())

        stops = 0
        m1_done = False
        pos = None
        day_r = 0.0
        n_trades = 0

        for _, r in g[g["hm_ny"] >= "09:30"].iterrows():
            h, l, c, sp = float(r["High"]), float(r["Low"]), float(r["Close"]), float(r["Spread"])
            if pos is not None:
                side, sl, tp, risk_r = pos
                if (l <= sl) if side == 1 else (h >= sl):
                    day_r -= risk_r; n_trades += 1; stops += 1; pos = None
                    continue
                elif (h >= tp) if side == 1 else (l <= tp):
                    day_r += rr; n_trades += 1; pos = None
                    continue
            if stops >= max_stops:
                break
            if not m1_done:
                sig = 1 if c > hi else (-1 if c < lo else 0)
                if sig:
                    m1_done = True
                    cost = sp + slip
                    entry = (hi + cost) if sig == 1 else (lo - cost)
                    sl = entry - sl_pts if sig == 1 else entry + sl_pts
                    tp = entry + sl_pts * rr if sig == 1 else entry - sl_pts * rr
                    risk_r = 1.0 + (cost / sl_pts)
                    pos = (sig, sl, tp, risk_r)
                    continue

        if n_trades > 0:
            records.append({"date_ny": date_ny, "year": int(date_ny[:4]), "r": day_r, "n": n_trades})
    return pd.DataFrame(records)

def metrics(s, label):
    arr = s.to_numpy(dtype=float) if len(s) else np.array([0.0])
    eq = np.cumsum(arr)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    net = float(arr.sum())
    ratio = round(net / dd, 1) if dd > 0 else 0.0
    neg_days = int((arr < 0).sum())
    pos_days = int((arr > 0).sum())
    return {
        "scope": label,
        "days": len(arr),
        "pos_d": pos_days,
        "neg_d": neg_days,
        "net_R": round(net, 2),
        "dd_R": round(dd, 2),
        "ratio": ratio,
    }

d_ustec = daily_r_series(load_sym("USTEC"), PARAMS["USTEC"]).rename(columns={"r": "ustec_r", "n": "ustec_n"})
d_us30  = daily_r_series(load_sym("US30"),  PARAMS["US30"]).rename(columns={"r": "us30_r",  "n": "us30_n"})

m = pd.merge(d_ustec, d_us30, on=["date_ny", "year"], how="outer").fillna(0.0)
m["eq_sum_r"] = m["ustec_r"] + m["us30_r"]
m["half_half_r"] = 0.5 * m["ustec_r"] + 0.5 * m["us30_r"]
m = m.sort_values("date_ny").reset_index(drop=True)

out_csv = os.path.expanduser("~/proyectos/portafolio_ustec_us30_rr3.csv")
m.to_csv(out_csv, index=False)

m_no25 = m[m["year"] != 2025]
rows = [
    metrics(m["ustec_r"],     "USTEC_2020-2026"),
    metrics(m["us30_r"],      "US30_2020-2026"),
    metrics(m["eq_sum_r"],    "SUMA_2020-2026"),
    metrics(m_no25["eq_sum_r"],"SUMA_sin_2025"),
    metrics(m["half_half_r"], "50_50_2020-2026"),
    metrics(m_no25["half_half_r"],"50_50_sin_2025"),
]
print(pd.DataFrame(rows).to_string(index=False))
print("\nPeor dia combinado (eq_sum_r):", round(float(m["eq_sum_r"].min()), 2), "R")
print("Guardado en:", out_csv)
