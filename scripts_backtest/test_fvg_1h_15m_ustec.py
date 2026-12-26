import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USC = 10000.0  # $100 USD = 10,000 USC


def load_ustec():
    files = sorted(glob.glob(os.path.join(BASE_DIR, "USTEC_*_5m.csv")))
    if not files:
        raise FileNotFoundError("No se encontraron archivos USTEC_*_5m.csv en ~/proyectos/")
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp") for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    df15 = df5.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Spread": "mean"
    }).dropna()

    df1h = df5.resample("1h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()

    # Detectar estado FVG 1H vigente (solo velas cerradas: shift(1) al alinear)
    h1 = df1h["High"].to_numpy()
    l1 = df1h["Low"].to_numpy()
    c1 = df1h["Close"].to_numpy()
    n1 = len(df1h)

    fvg1h_dir = np.zeros(n1, dtype=np.int8)  # +1 alcista, -1 bajista, 0 ninguno
    bull_low = bull_high = bear_low = bear_high = np.nan
    bull_age = bear_age = 999

    for i in range(2, n1):
        bull_age += 1
        bear_age += 1

        # Invalidar si cierra rompiendo el FVG o expira (24h)
        if not np.isnan(bull_low) and (c1[i] < bull_low or bull_age > 24):
            bull_low = bull_high = np.nan
        if not np.isnan(bear_high) and (c1[i] > bear_high or bear_age > 24):
            bear_low = bear_high = np.nan

        # Nuevo FVG 1H (3 velas: i-2, i-1, i)
        if l1[i] > h1[i - 2]:
            bull_low, bull_high, bull_age = h1[i - 2], l1[i], 0
        elif h1[i] < l1[i - 2]:
            bear_low, bear_high, bear_age = h1[i], l1[i - 2], 0

        has_bull = not np.isnan(bull_low)
        has_bear = not np.isnan(bear_low)
        if has_bull and not has_bear:
            fvg1h_dir[i] = 1
        elif has_bear and not has_bull:
            fvg1h_dir[i] = -1
        elif has_bull and has_bear:
            fvg1h_dir[i] = 1 if bull_age < bear_age else -1

    s1h = pd.Series(fvg1h_dir, index=df1h.index).shift(1)
    df15["FVG1H"] = s1h.reindex(df15.index, method="ffill").fillna(0).astype(np.int8)
    return df15.dropna()


def in_session(t, sess):
    if sess == "NY":
        return time(8, 0) <= t <= time(12, 30)
    if sess == "ASIA":
        return t >= time(19, 0) or t <= time(2, 0)
    # AMBAS
    return (time(8, 0) <= t <= time(12, 30)) or (t >= time(19, 0) or t <= time(2, 0))


def run_fvg(df, sess="AMBAS", rr=2.5, sp_mult=1.0, min_sl=15.0, max_sl=150.0, min_gap=2.0):
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy() * sp_mult
    f1h = df["FVG1H"].to_numpy()
    times = df.index.time
    days = df.index.date
    idx = df.index

    trades = []
    in_t = False
    dr = entry = sl = tp = dist = cur_day = None
    dt = dl = 0

    # FVG 15m activo
    b_lo = b_hi = s_lo = s_hi = np.nan
    b_age = s_age = 999

    for i in range(3, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        b_age += 1
        s_age += 1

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
                trades.append((idx[i], r_mult))
                in_t = False
            continue

        # Detectar nuevo FVG 15m (cerrado en i-1 para no usar vela futura)
        if low[i - 1] > hig[i - 3] and (low[i - 1] - hig[i - 3]) >= min_gap:
            b_lo, b_hi, b_age = hig[i - 3], low[i - 1], 0
        if hig[i - 1] < low[i - 3] and (low[i - 3] - hig[i - 1]) >= min_gap:
            s_lo, s_hi, s_age = hig[i - 1], low[i - 3], 0

        # Expiracion / invalidacion de FVG 15m
        if not np.isnan(b_lo) and (cls[i - 1] < b_lo or b_age > 16):
            b_lo = b_hi = np.nan
        if not np.isnan(s_hi) and (cls[i - 1] > s_hi or s_age > 16):
            s_lo = s_hi = np.nan

        if not in_session(times[i], sess):
            continue
        if dt >= 2 or dl >= 1:
            continue

        sp = spr[i]
        # Compra: FVG 1H alcista + toque al FVG 15m alcista + cierre alcista dentro/sobre zona
        if (
            f1h[i] == 1
            and not np.isnan(b_lo)
            and low[i] <= b_hi
            and cls[i] > b_lo
            and cls[i] > opn[i]
        ):
            entry_p = cls[i] + sp
            sl_p = min(b_lo, low[i]) - sp
            d_sl = entry_p - sl_p
            if min_sl <= d_sl <= max_sl and sp <= d_sl * 0.20:
                dr, entry, dist, sl, tp, in_t, dt = "L", entry_p, d_sl, sl_p, entry_p + d_sl * rr, True, dt + 1
                b_lo = b_hi = np.nan

        # Venta: FVG 1H bajista + toque al FVG 15m bajista + cierre bajista dentro/bajo zona
        elif (
            f1h[i] == -1
            and not np.isnan(s_hi)
            and hig[i] >= s_lo
            and cls[i] < s_hi
            and cls[i] < opn[i]
        ):
            entry_p = cls[i]
            sl_p = max(s_hi, hig[i]) + sp
            d_sl = sl_p - entry_p
            if min_sl <= d_sl <= max_sl and sp <= d_sl * 0.20:
                dr, entry, dist, sl, tp, in_t, dt = "S", entry_p, d_sl, sl_p, entry_p - d_sl * rr, True, dt + 1
                s_lo = s_hi = np.nan

    return pd.DataFrame(trades, columns=["ts", "r_net"])


def eval_res(label, tdf, risk_pct=0.01):
    if tdf.empty:
        print(f"{label:<26} | Sin trades")
        return
    gp = tdf.loc[tdf["r_net"] > 0, "r_net"].sum()
    gl = abs(tdf.loc[tdf["r_net"] < 0, "r_net"].sum())
    pf = gp / gl if gl > 0 else 0.0

    bal = peak = INITIAL_USC
    mdd = 0.0
    for r in tdf["r_net"].to_numpy():
        bal += bal * risk_pct * r
        if bal > peak:
            peak = bal
        dd = (peak - bal) / peak * 100.0
        if dd > mdd:
            mdd = dd

    print(
        f"{label:<26} | N={len(tdf):4d} ({len(tdf)/84:4.1f}/m) | "
        f"WR={(tdf['r_net']>0).mean()*100:4.1f}% | Exp={tdf['r_net'].mean():+.3f}R | "
        f"PF={pf:.2f} | Sum={tdf['r_net'].sum():+6.1f}R | Fin=${bal/100:6.2f} (DD {mdd:4.1f}%)"
    )


print("Cargando USTEC (5m -> 15m / 1H)...")
df_u = load_ustec()

for sp_name, sp_m in [("Spread Base (1.0x)", 1.0), ("Spread Cent (1.8x)", 1.8)]:
    print("\n" + "=" * 86)
    print(f"USTEC/NAS100 | FVG 1H + FVG 15m | Riesgo 1.0% ($100 USD) | {sp_name}")
    print("=" * 86)
    for sess in ["NY", "ASIA", "AMBAS"]:
        for rr in [2.0, 2.5, 3.0]:
            tdf = run_fvg(df_u, sess=sess, rr=rr, sp_mult=sp_m)
            eval_res(f"{sess:<5} | RR {rr:.1f}", tdf, risk_pct=0.01)

print("\nRef. 15m NY Cent 1.8x (1%/0.5%): N=1148 | Fin=$335.74 (DD 23.5%)")
