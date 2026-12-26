import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USC = 10000.0  # $100 USD = 10,000 USC
SP_MULT = 1.8          # Spread estimado Exness Standard Cent


def load_data(sym):
    files = sorted(glob.glob(os.path.join(BASE_DIR, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    # ATR 5m para referencia de volatilidad
    pc5 = df5["Close"].shift(1)
    tr5 = pd.concat([
        df5["High"] - df5["Low"],
        (df5["High"] - pc5).abs(),
        (df5["Low"] - pc5).abs(),
    ], axis=1).max(axis=1)
    df5["ATR5"] = tr5.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # Contexto 15m (EMA20/EMA50 y rango de las ultimas 4 velas para acumulacion)
    df15 = df5.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    df15["E20_15"] = df15["Close"].ewm(span=20, adjust=False).mean()
    df15["E50_15"] = df15["Close"].ewm(span=50, adjust=False).mean()
    df15["R15_avg"] = (df15["High"] - df15["Low"]).rolling(12).mean()
    df15["R15_prev"] = (df15["High"] - df15["Low"]).shift(1)
    df15["Comp_15"] = (df15["R15_prev"] <= df15["R15_avg"] * 1.15).astype(int)

    # Vela CRT 1H anterior cerrada (sin look-ahead)
    df1h = df5.resample("1h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    df1h["CRT_H"] = df1h["High"].shift(1)
    df1h["CRT_L"] = df1h["Low"].shift(1)
    df1h["CRT_RNG"] = df1h["CRT_H"] - df1h["CRT_L"]
    df1h["CRT_ATR"] = df1h["CRT_RNG"].rolling(14).mean().shift(1)

    for col in ["E20_15", "E50_15", "Comp_15"]:
        df5[col] = df15[col].shift(1).reindex(df5.index, method="ffill")
    for col in ["CRT_H", "CRT_L", "CRT_RNG", "CRT_ATR"]:
        df5[col] = df1h[col].reindex(df5.index, method="ffill")

    return df5.dropna()


def run_crt(sym, df, max_sp, min_sl, max_sl, tp_mode="RR", rr=2.5, use_15m_filter=False):
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy() * SP_MULT
    crt_h = df["CRT_H"].to_numpy()
    crt_l = df["CRT_L"].to_numpy()
    crt_rng = df["CRT_RNG"].to_numpy()
    crt_atr = df["CRT_ATR"].to_numpy()
    e20_15 = df["E20_15"].to_numpy()
    e50_15 = df["E50_15"].to_numpy()
    comp_15 = df["Comp_15"].to_numpy()
    days = df.index.date
    times = df.index.time
    idx = df.index

    trades = []
    in_t = False
    dr = entry = sl = tp = dist = cur_day = None
    dt = dl = 0

    for i in range(4, len(df)):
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
        if dt >= 2 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp * SP_MULT:
            continue
        if crt_rng[i] < crt_atr[i] * 0.6:
            continue

        # Sweep en la vela actual o previa, cerrando de vuelta dentro del rango CRT
        sweep_low_1 = (low[i] < crt_l[i]) and (cls[i] > crt_l[i]) and (cls[i] > opn[i])
        sweep_low_2 = (low[i - 1] < crt_l[i]) and (cls[i - 1] <= crt_l[i]) and (cls[i] > crt_l[i]) and (cls[i] > opn[i])

        sweep_high_1 = (hig[i] > crt_h[i]) and (cls[i] < crt_h[i]) and (cls[i] < opn[i])
        sweep_high_2 = (hig[i - 1] > crt_h[i]) and (cls[i - 1] >= crt_h[i]) and (cls[i] < crt_h[i]) and (cls[i] < opn[i])

        up = sweep_low_1 or sweep_low_2
        dn = sweep_high_1 or sweep_high_2

        if use_15m_filter:
            up = up and (e20_15[i] > e50_15[i]) and (comp_15[i] == 1)
            dn = dn and (e20_15[i] < e50_15[i]) and (comp_15[i] == 1)

        if up:
            sw_low = min(low[i], low[i - 1])
            entry_p = cls[i] + sp
            d_sl = entry_p - (sw_low - sp)
            if min_sl <= d_sl <= max_sl and sp <= d_sl * 0.15:
                tp_p = crt_h[i] if tp_mode == "CRT" else entry_p + d_sl * rr
                if (tp_p - entry_p) / d_sl >= 1.5:
                    dr, entry, dist, sl, tp, in_t, dt = "L", entry_p, d_sl, sw_low - sp, tp_p, True, dt + 1
        elif dn:
            sw_high = max(hig[i], hig[i - 1])
            entry_p = cls[i]
            d_sl = (sw_high + sp) - entry_p
            if min_sl <= d_sl <= max_sl and sp <= d_sl * 0.15:
                tp_p = crt_l[i] if tp_mode == "CRT" else entry_p - d_sl * rr
                if (entry_p - tp_p) / d_sl >= 1.5:
                    dr, entry, dist, sl, tp, in_t, dt = "S", entry_p, d_sl, sw_high + sp, tp_p, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "sym", "r_net"])


def eval_variant(label, tdf):
    if tdf.empty:
        print(f"{label:<32} | Sin trades")
        return
    gp = tdf.loc[tdf["r_net"] > 0, "r_net"].sum()
    gl = abs(tdf.loc[tdf["r_net"] < 0, "r_net"].sum())
    pf = gp / gl if gl > 0 else 0.0

    # Compuesto $100 USD (1.00% XAU / 0.50% US30)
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


print("Cargando US30 y XAUUSD (5m -> 15m -> 1H CRT)...")
d_u = load_data("US30")
d_x = load_data("XAUUSD")

variants = [
    ("CRT puro -> TP CRT opuesto",      "CRT", 2.5, False),
    ("CRT puro -> TP RR 2.5",           "RR",  2.5, False),
    ("CRT puro -> TP RR 3.0",           "RR",  3.0, False),
    ("CRT + 15m (tend+comp) -> TP CRT", "CRT", 2.5, True),
    ("CRT + 15m (tend+comp) -> RR 2.5", "RR",  2.5, True),
    ("CRT + 15m (tend+comp) -> RR 3.0", "RR",  3.0, True),
]

print("\n=== TURBO 2: CRT + PO3 (1H -> 15m -> 5m) | SPREAD CENT 1.8x ===")
for label, tpm, rr, f15 in variants:
    t_all = pd.concat([
        run_crt("US30", d_u, 5.0, 50.0, 260.0, tpm, rr, f15),
        run_crt("XAUUSD", d_x, 0.40, 3.5, 22.0, tpm, rr, f15),
    ]).sort_values("ts").reset_index(drop=True)
    eval_variant(label, t_all)

print("\nRef. 15m NY Cent 1.8x (1%/0.5%)  | N=1148 (13.7/m) | Fin=$335.74 (DD 23.5%)")
