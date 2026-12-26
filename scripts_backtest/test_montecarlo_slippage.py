import glob
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.0035
COMM_PER_LOT_RT = 7.0
MAX_TRADES_PER_DAY = 2
MAX_LOSSES_PER_DAY = 2


def load_1h(sym, calc_twap=False):
    files = sorted(glob.glob(os.path.join(BASE_DIR, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    agg_dict = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Spread": "mean"}
    if calc_twap:
        tp5 = (df5["High"] + df5["Low"] + df5["Close"]) / 3.0
        df5["TWAP_D"] = tp5.groupby(df5.index.date).expanding().mean().reset_index(level=0, drop=True)
        agg_dict["TWAP_D"] = "last"

    df = df5.resample("1h").agg(agg_dict).dropna()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    d = df["Close"].diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

    pc = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - pc).abs(),
        (df["Low"] - pc).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    htf = df5["Close"].resample("4h").last().dropna()
    df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
    return df.dropna()


def sim_symbol(sym, df, mult, max_sp, min_sl, use_twap):
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy()
    twap = df["TWAP_D"].to_numpy() if use_twap else None
    e20 = df["EMA20"].to_numpy()
    e50 = df["EMA50"].to_numpy()
    e200 = df["EMA200"].to_numpy()
    h200 = df["HTF_EMA200"].to_numpy()
    rsi = df["RSI14"].to_numpy()
    atr = df["ATR14"].to_numpy()
    bar_rng = hig - low
    days = df.index.date
    idx = df.index

    trades = []
    in_t = False
    dr = entry = sl = tp = lot = cur_day = None
    dt = dl = 0

    for i in range(5, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            ep = res = None
            if dr == "L":
                if low[i] <= sl:
                    ep, res = sl, "L"
                elif hig[i] >= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (ep - entry) * lot * mult
            else:
                if hig[i] >= sl:
                    ep, res = sl, "L"
                elif low[i] <= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (entry - ep) * lot * mult

            if ep is not None:
                net = gross - (lot * COMM_PER_LOT_RT)
                if res == "L":
                    dl += 1
                trades.append((idx[i], sym, lot, mult, net))
                in_t = False
            continue

        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY:
            continue
        sp = spr[i]
        if sp > max_sp or bar_rng[i] < atr[i] * 0.8:
            continue

        r_low, r_high = low[i - 3:i], hig[i - 3:i]
        r_cls, r_e20, r_e50, r_rsi = cls[i - 3:i], e20[i - 3:i], e50[i - 3:i], rsi[i - 3:i]

        up = (
            cls[i] > h200[i] and cls[i] > e200[i] and e20[i] > e50[i]
            and e20[i] > e20[i - 1] and np.any(r_low <= r_e20)
            and np.all(r_cls >= r_e50) and r_rsi.min() > 45.0
            and cls[i] > opn[i] and cls[i] > e20[i]
        )
        dn = (
            cls[i] < h200[i] and cls[i] < e200[i] and e20[i] < e50[i]
            and e20[i] < e20[i - 1] and np.any(r_high >= r_e20)
            and np.all(r_cls <= r_e50) and r_rsi.max() < 55.0
            and cls[i] < opn[i] and cls[i] < e20[i]
        )

        if use_twap:
            not_ext = abs(cls[i] - twap[i]) <= 2.5 * atr[i]
            up = up and (cls[i] > twap[i]) and not_ext
            dn = dn and (cls[i] < twap[i]) and not_ext

        if up:
            d_sl = cls[i] - (r_low.min() - sp)
            if d_sl >= min_sl:
                lot = round((INITIAL_USD * RISK_PCT) / (d_sl * mult), 2)
                if lot > 0:
                    dr, entry = "L", cls[i] + sp
                    sl, tp, in_t, dt = entry - d_sl, entry + d_sl * 2.0, True, dt + 1
        elif dn:
            d_sl = (r_high.max() + sp) - cls[i]
            if d_sl >= min_sl:
                lot = round((INITIAL_USD * RISK_PCT) / (d_sl * mult), 2)
                if lot > 0:
                    dr, entry = "S", cls[i]
                    sl, tp, in_t, dt = entry + d_sl, entry - d_sl * 2.0, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "sym", "lot", "mult", "net"])


print("Cargando US30 y XAUUSD...")
df_u = load_1h("US30", calc_twap=True)
df_x = load_1h("XAUUSD", calc_twap=False)

tdf = pd.concat([
    sim_symbol("US30", df_u, 1.0, 5.0, 150.0, True),
    sim_symbol("XAUUSD", df_x, 100.0, 0.40, 8.0, False),
]).sort_values("ts").reset_index(drop=True)

# 1. Prueba de Slippage extra (round-trip)
print("\n=== 1. ESTRES DE SLIPPAGE EXTRA (Round-Trip por trade) ===")
slip_cases = [
    ("0.0 pts (Base)", 0.0, 0.0),
    ("Leve (US30 0.5 | XAU 0.05)", 0.5, 0.05),
    ("Moderado (US30 1.0 | XAU 0.10)", 1.0, 0.10),
    ("Alto (US30 2.0 | XAU 0.20)", 2.0, 0.20),
    ("Extremo (US30 3.0 | XAU 0.30)", 3.0, 0.30),
]
s_rows = []
for label, s_u, s_x in slip_cases:
    slip_pts = np.where(tdf["sym"] == "US30", s_u, s_x)
    adj = tdf["net"] - (slip_pts * tdf["lot"] * tdf["mult"])
    eq = INITIAL_USD + adj.cumsum()
    peak = eq.cummax().clip(lower=INITIAL_USD)
    dd = ((peak - eq) / peak * 100.0).max()
    gp = adj[adj > 0].sum()
    gl = abs(adj[adj < 0].sum())
    pf = gp / gl if gl > 0 else 0.0
    s_rows.append({
        "Escenario": label,
        "Neto$": round(adj.sum(), 0),
        "PF": round(pf, 2),
        "MaxDD%": round(dd, 2),
    })
print(pd.DataFrame(s_rows).to_string(index=False))

# 2. Simulación Monte Carlo (5,000 permutaciones)
print("\n=== 2. MONTE CARLO (5,000 simulaciones | 819 trades) ===")
rng = np.random.default_rng(42)
pnls = tdf["net"].to_numpy()
N_SIM = 5000
dds = np.empty(N_SIM)

for k in range(N_SIM):
    perm = rng.permutation(pnls)
    eq = INITIAL_USD + np.cumsum(perm)
    peak = np.maximum(INITIAL_USD, np.maximum.accumulate(eq))
    dds[k] = np.max((peak - eq) / peak * 100.0)

print(f"Max DD Historico real : 7.09%")
print(f"Max DD Mediana (P50)  : {np.percentile(dds, 50):.2f}%")
print(f"Max DD Percentil 75   : {np.percentile(dds, 75):.2f}%")
print(f"Max DD Percentil 90   : {np.percentile(dds, 90):.2f}%")
print(f"Max DD Percentil 95   : {np.percentile(dds, 95):.2f}%")
print(f"Max DD Peor (P99)     : {np.percentile(dds, 99):.2f}%")
print(f"Prob. de tocar >= 8%  : {(dds >= 8.0).mean() * 100:.1f}%")
print(f"Prob. de tocar >= 10% : {(dds >= 10.0).mean() * 100:.1f}%")
