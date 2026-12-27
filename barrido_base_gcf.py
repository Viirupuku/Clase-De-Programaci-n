import numpy as np
import pandas as pd
import yfinance as yf

R_USD = 75.0
FRENO_R = -1.5
TOPE_R = 4.0
META_USD = 1250.0
EOD_LIMIT = -1000.0

df = yf.download("GC=F", period="60d", interval="5m", progress=False, auto_adjust=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df.index = pd.to_datetime(df.index)
if df.index.tz is None:
    df.index = df.index.tz_localize("UTC")
df = df.tz_convert("America/New_York").between_time("07:00", "12:00").copy()
df["fecha"] = df.index.date
df["ema100"] = df["Close"].ewm(span=100, adjust=False).mean()
df["ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["ema3"] = df["Close"].ewm(span=3, adjust=False).mean()

tr = np.maximum(
    df["High"] - df["Low"],
    np.maximum(
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs(),
    ),
)
df["atr"] = tr.rolling(14).mean()
df = df.dropna()
grupos = [(fecha, g.reset_index(drop=True)) for fecha, g in df.groupby("fecha")]

def simular_cfg(be_r, tp_r):
    res_dia = {}
    for fecha, g in grupos:
        r_dia = 0.0
        for i in range(1, len(g) - 12):
            if r_dia <= FRENO_R or r_dia >= TOPE_R:
                break
            cruce_up = g.loc[i - 1, "ema3"] <= g.loc[i - 1, "ema20"] and g.loc[i, "ema3"] > g.loc[i, "ema20"]
            cruce_dn = g.loc[i - 1, "ema3"] >= g.loc[i - 1, "ema20"] and g.loc[i, "ema3"] < g.loc[i, "ema20"]
            close = float(g.loc[i, "Close"])
            atr = float(g.loc[i, "atr"])
            if atr <= 0:
                continue
            lado = 1 if (cruce_up and close > float(g.loc[i, "ema100"])) else (-1 if (cruce_dn and close < float(g.loc[i, "ema100"])) else 0)
            if lado == 0:
                continue

            entry = close
            sl = entry - lado * atr
            tp = entry + lado * tp_r * atr
            be_trigger = entry + lado * be_r * atr if be_r is not None else None
            be_activo = False
            res = 0.0

            for j in range(i + 1, min(i + 13, len(g))):
                hi = float(g.loc[j, "High"])
                lo = float(g.loc[j, "Low"])
                if lado == 1:
                    if be_trigger is not None and hi >= be_trigger:
                        be_activo = True
                        sl = max(sl, entry)
                    if lo <= sl:
                        res = 0.0 if (be_activo and sl >= entry) else -1.0
                        break
                    if hi >= tp:
                        res = tp_r
                        break
                else:
                    if be_trigger is not None and lo <= be_trigger:
                        be_activo = True
                        sl = min(sl, entry)
                    if hi >= sl:
                        res = 0.0 if (be_activo and sl <= entry) else -1.0
                        break
                    if lo <= tp:
                        res = tp_r
                        break
            r_dia += res
        res_dia[fecha] = max(FRENO_R, min(TOPE_R, r_dia))

    s = pd.Series(res_dia)
    pnl = s * R_USD
    eq = pnl.cumsum()
    dd = (eq - eq.cummax()).min()
    rng = np.random.default_rng(42)
    vals = s.to_numpy()
    pasan, sobreviven = 0, 0
    for _ in range(500):
        muestra = rng.choice(vals, size=min(30, len(vals)), replace=True) * R_USD
        c = np.cumsum(muestra)
        peak = np.maximum.accumulate(np.insert(c, 0, 0.0))[1:]
        worst = (c - peak).min()
        if c.max() >= META_USD and worst > EOD_LIMIT:
            pasan += 1
        if worst > EOD_LIMIT:
            sobreviven += 1
    return pnl.sum(), dd, pasan / 5.0, sobreviven / 5.0

print(f"{'BE':>5s} | {'TP':>4s} | {'PnL':>9s} | {'DD_max':>9s} | {'Pass':>6s} | {'EOD_OK':>6s}")
print("-" * 56)
for be_r in [None, 0.5, 1.0, 1.5]:
    for tp_r in [1.5, 2.0, 2.5, 3.0]:
        pnl, dd, p, eod = simular_cfg(be_r, tp_r)
        be_lbl = "OFF" if be_r is None else f"{be_r:.1f}R"
        print(f"{be_lbl:>5s} | {tp_r:3.1f}R | ${pnl:8.2f} | ${dd:8.2f} | {p:5.1f}% | {eod:5.1f}%")
