import glob
import os
from datetime import time, timedelta
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USC = 10000.0  # $100 USD = 10,000 USC
SP_MULT = 1.8          # Spread estimado Exness Standard Cent


def load_15m_with_ranges(sym):
    files = sorted(glob.glob(os.path.join(BASE_DIR, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    df = df5.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Spread": "mean"
    }).dropna()

    # Tendencia mayor 1H EMA 200 (cerrada, sin look-ahead)
    htf = df5["Close"].resample("1h").last().dropna()
    df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")

    df["date"] = df.index.date
    df["t"] = df.index.time

    # --- Rango 1: Pre-NY (07:00 - 07:59 NY) ---
    pre_ny = df[(df["t"] >= time(7, 0)) & (df["t"] < time(8, 0))]
    pre_hl = pre_ny.groupby("date").agg(PRE_H=("High", "max"), PRE_L=("Low", "min"))
    df = df.join(pre_hl, on="date")

    # --- Rango 2: Asiatico (19:00 del dia anterior - 01:59 NY) ---
    asia_mask = (df["t"] >= time(19, 0)) | (df["t"] < time(2, 0))
    asia_df = df[asia_mask].copy()
    asia_df["asia_day"] = np.where(
        asia_df["t"] >= time(19, 0),
        (asia_df.index + timedelta(days=1)).date,
        asia_df["date"],
    )
    asia_hl = asia_df.groupby("asia_day").agg(ASIA_H=("High", "max"), ASIA_L=("Low", "min"))
    df = df.join(asia_hl, on="date")

    return df.dropna()


def run_fixed_crt(sym, df, rng_type, max_sp, min_sl, max_sl, tp_mode="RR", rr=2.5, use_htf=False):
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy() * SP_MULT
    h200 = df["HTF_EMA200"].to_numpy()
    rh = df["PRE_H" if rng_type == "PRE" else "ASIA_H"].to_numpy()
    rl = df["PRE_L" if rng_type == "PRE" else "ASIA_L"].to_numpy()
    days = df.index.date
    times = df.index.time
    idx = df.index

    trades = []
    in_t = False
    dr = entry = sl = tp = dist = cur_day = None
    dt = dl = 0

    for i in range(3, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            r_mult = None
            if dr == "L":
                if low[i] <= sl:
                    r_mult = -1.0
                elif hig[i] >= tp:
                    r_mult = (tp - entry) / dist
            else:
                if hig[i] >= sl:
                    r_mult = -1.0
                elif low[i] <= tp:
                    r_mult = (entry - tp) / dist

            if r_mult is not None:
                if r_mult < 0:
                    dl += 1
                trades.append((idx[i], sym, r_mult))
                in_t = False
            continue

        if not (time(8, 0) <= times[i] <= time(12, 30)):
            continue
        if dt >= 1 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp * SP_MULT:
            continue

        # Sweep de 1 o 2 velas de 15m volviendo a cerrar dentro del rango fijo
        sw_l1 = (low[i] < rl[i]) and (cls[i] > rl[i]) and (cls[i] > opn[i])
        sw_l2 = (low[i - 1] < rl[i]) and (cls[i - 1] <= rl[i]) and (cls[i] > rl[i]) and (cls[i] > opn[i])
        sw_h1 = (hig[i] > rh[i]) and (cls[i] < rh[i]) and (cls[i] < opn[i])
        sw_h2 = (hig[i - 1] > rh[i]) and (cls[i - 1] >= rh[i]) and (cls[i] < rh[i]) and (cls[i] < opn[i])

        up = sw_l1 or sw_l2
        dn = sw_h1 or sw_h2

        if use_htf:
            up = up and (cls[i] > h200[i])
            dn = dn and (cls[i] < h200[i])

        if up:
            sw_low = min(low[i], low[i - 1])
            entry_p = cls[i] + sp
            d_sl = entry_p - (sw_low - sp)
            if min_sl <= d_sl <= max_sl and sp <= d_sl * 0.15:
                tp_p = rh[i] if tp_mode == "OPP" else entry_p + d_sl * rr
                if (tp_p - entry_p) / d_sl >= 1.5:
                    dr, entry, dist, sl, tp, in_t, dt = "L", entry_p, d_sl, sw_low - sp, tp_p, True, dt + 1
        elif dn:
            sw_high = max(hig[i], hig[i - 1])
            entry_p = cls[i]
            d_sl = (sw_high + sp) - entry_p
            if min_sl <= d_sl <= max_sl and sp <= d_sl * 0.15:
                tp_p = rl[i] if tp_mode == "OPP" else entry_p - d_sl * rr
                if (entry_p - tp_p) / d_sl >= 1.5:
                    dr, entry, dist, sl, tp, in_t, dt = "S", entry_p, d_sl, sw_high + sp, tp_p, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "sym", "r_net"])


def report(label, tdf):
    if tdf.empty:
        print(f"{label:<32} | Sin trades")
        return
    gp = tdf.loc[tdf["r_net"] > 0, "r_net"].sum()
    gl = abs(tdf.loc[tdf["r_net"] < 0, "r_net"].sum())
    pf = gp / gl if gl > 0 else 0.0

    bal = peak = INITIAL_USC
    mdd = 0.0
    for row in tdf.itertuples(index=False):
        rk = 0.01 if row.sym == "XAUUSD" else 0.005
        bal += bal * rk * row.r_net
        if bal > peak:
            peak = bal
        dd = (peak - bal) / peak * 100.0
        if dd > mdd:
            mdd = dd

    print(
        f"{label:<32} | N={len(tdf):4d} ({len(tdf)/84:4.1f}/m) | "
        f"WR={(tdf['r_net']>0).mean()*100:4.1f}% | Exp={tdf['r_net'].mean():+.3f}R | "
        f"PF={pf:.2f} | Sum={tdf['r_net'].sum():+6.1f}R | Fin=${bal/100:6.2f} (DD {mdd:4.1f}%)"
    )


print("Cargando US30 y XAUUSD (15m + rangos fijos)...")
d_u = load_15m_with_ranges("US30")
d_x = load_15m_with_ranges("XAUUSD")

tests = [
    ("Pre-NY 07-08 -> TP Opuesto",        "PRE",  "OPP", 2.5, False),
    ("Pre-NY 07-08 -> RR 2.5",            "PRE",  "RR",  2.5, False),
    ("Pre-NY 07-08 + 1H200 -> RR 2.5",    "PRE",  "RR",  2.5, True),
    ("Asia 19-02 -> TP Opuesto",          "ASIA", "OPP", 2.5, False),
    ("Asia 19-02 -> RR 2.5",              "ASIA", "RR",  2.5, False),
    ("Asia 19-02 + 1H200 -> RR 2.5",      "ASIA", "RR",  2.5, True),
]

print("\n=== CRT RANGO FIJO EN 15m (08:00-12:30 NY) | SPREAD CENT 1.8x ===")
for label, rng_t, tpm, rr, htf in tests:
    t_all = pd.concat([
        run_fixed_crt("US30", d_u, rng_t, 5.0, 60.0, 300.0, tpm, rr, htf),
        run_fixed_crt("XAUUSD", d_x, rng_t, 0.40, 4.0, 25.0, tpm, rr, htf),
    ]).sort_values("ts").reset_index(drop=True)
    report(label, t_all)

print("\nRef. 15m NY Cent 1.8x (1%/0.5%)  | N=1148 (13.7/m) | Fin=$335.74 (DD 23.5%)")
