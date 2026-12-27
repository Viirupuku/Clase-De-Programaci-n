import numpy as np
import pandas as pd
import yfinance as yf

R_USD = 75.0
FRENO_R = -1.5
TOPE_R = 4.0
META_USD = 1250.0
EOD_LIMIT = -1000.0

def descargar_y_preparar(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="60d", interval="5m", progress=False, auto_adjust=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df = df.tz_convert("America/New_York")
    df = df.between_time("07:00", "12:00").copy()
    df["fecha"] = df.index.date

    # Indicadores base + VWAP intradia diario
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
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, np.nan).fillna(1.0)
    df["vwap"] = (tp * vol).groupby(df["fecha"]).cumsum() / vol.groupby(df["fecha"]).cumsum()
    return df.dropna()

def simular(df: pd.DataFrame, usar_vwap: bool) -> pd.Series:
    resultados_dia = {}
    for fecha, g in df.groupby("fecha"):
        g = g.reset_index(drop=True)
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

            lado = 0
            if cruce_up and close > float(g.loc[i, "ema100"]):
                if (not usar_vwap) or (close > float(g.loc[i, "vwap"])):
                    lado = 1
            elif cruce_dn and close < float(g.loc[i, "ema100"]):
                if (not usar_vwap) or (close < float(g.loc[i, "vwap"])):
                    lado = -1
            if lado == 0:
                continue

            # SL 1.0 ATR, TP 2.0 ATR (2R) en las siguientes 12 velas (1h)
            entry = close
            sl = entry - lado * atr
            tp = entry + lado * 2.0 * atr
            res = 0.0
            for j in range(i + 1, min(i + 13, len(g))):
                hi = float(g.loc[j, "High"])
                lo = float(g.loc[j, "Low"])
                if lado == 1:
                    if lo <= sl:
                        res = -1.0
                        break
                    if hi >= tp:
                        res = 2.0
                        break
                else:
                    if hi >= sl:
                        res = -1.0
                        break
                    if lo <= tp:
                        res = 2.0
                        break
            r_dia += res
        resultados_dia[fecha] = max(FRENO_R, min(TOPE_R, r_dia))
    return pd.Series(resultados_dia)

def resumen(serie_r: pd.Series, nombre: str):
    pnl = serie_r * R_USD
    eq = pnl.cumsum()
    dd = (eq - eq.cummax()).min()
    rng = np.random.default_rng(42)
    vals = serie_r.to_numpy()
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
    print(
        f"{nombre:28s} | dias={len(serie_r):2d} | pnl=${pnl.sum():7.2f} | "
        f"dd=${dd:7.2f} | win_d={(serie_r>0).mean()*100:4.1f}% | "
        f"pass={pasan/5:4.1f}% | eod_ok={sobreviven/5:4.1f}%"
    )

for ticker in ["GC=F", "NQ=F"]:
    print(f"\n=== {ticker} (5m · 60d · 07:00-12:00 NY) ===")
    data = descargar_y_preparar(ticker)
    if data.empty:
        print("Sin datos descargados.")
        continue
    resumen(simular(data, usar_vwap=False), "Base_sin_VWAP")
    resumen(simular(data, usar_vwap=True), "Con_VWAP_real")
