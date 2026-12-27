from pathlib import Path
import numpy as np
import pandas as pd

R_USD = 75.0
FRENO_R = -1.5
TOPE_R = 4.0
META_USD = 1250.0
EOD_LIMIT = -1000.0
DATA_DIR = Path.home() / "datos_backtest"

def detectar_cols(df: pd.DataFrame):
    df.columns = [c.strip().lower() for c in df.columns]
    col_t = next((c for c in ["timestamp", "datetime", "time", "date", "gmt_time"] if c in df.columns), df.columns[0])
    def pick(cands):
        return next((c for c in cands if c in df.columns), None)
    return (
        col_t,
        pick(["open", "o"]),
        pick(["high", "h"]),
        pick(["low", "l"]),
        pick(["close", "c"]),
    )

def cargar_anio_5m(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    col_t, c_o, c_h, c_l, c_c = detectar_cols(df)
    idx = pd.to_datetime(df[col_t], errors="coerce", utc=True)
    df = df.assign(_dt=idx).dropna(subset=["_dt"]).set_index("_dt").sort_index()
    df = df.tz_convert("America/New_York").between_time("07:00", "12:00")
    out = pd.DataFrame({
        "open": pd.to_numeric(df[c_o], errors="coerce"),
        "high": pd.to_numeric(df[c_h], errors="coerce"),
        "low": pd.to_numeric(df[c_l], errors="coerce"),
        "close": pd.to_numeric(df[c_c], errors="coerce"),
    }, index=df.index).dropna()
    out["fecha"] = out.index.date
    out["ema100"] = out["close"].ewm(span=100, adjust=False).mean()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema3"] = out["close"].ewm(span=3, adjust=False).mean()
    tr = np.maximum(
        out["high"] - out["low"],
        np.maximum(
            (out["high"] - out["close"].shift(1)).abs(),
            (out["low"] - out["close"].shift(1)).abs(),
        ),
    )
    out["atr"] = tr.rolling(14).mean()
    return out.dropna(subset=["ema100", "ema20", "ema3", "atr"])

def simular_df(df: pd.DataFrame, be_r, tp_r) -> dict:
    res_dia = {}
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    e3 = df["ema3"].to_numpy()
    e20 = df["ema20"].to_numpy()
    e100 = df["ema100"].to_numpy()
    atrs = df["atr"].to_numpy()
    fechas = df["fecha"].to_numpy()

    # Cortes por día sin crear copias pesadas
    cambios = np.flatnonzero(fechas[1:] != fechas[:-1]) + 1
    inicios = np.r_[0, cambios]
    fines = np.r_[cambios, len(fechas)]

    for ini, fin in zip(inicios, fines):
        if fin - ini < 15:
            continue
        r_dia = 0.0
        for i in range(ini + 1, fin - 12):
            if r_dia <= FRENO_R or r_dia >= TOPE_R:
                break
            cruce_up = e3[i - 1] <= e20[i - 1] and e3[i] > e20[i]
            cruce_dn = e3[i - 1] >= e20[i - 1] and e3[i] < e20[i]
            atr = atrs[i]
            if atr <= 0:
                continue
            close = closes[i]
            lado = 1 if (cruce_up and close > e100[i]) else (-1 if (cruce_dn and close < e100[i]) else 0)
            if lado == 0:
                continue

            entry = close
            sl = entry - lado * atr
            tp = entry + lado * tp_r * atr
            be_trig = entry + lado * be_r * atr if be_r is not None else None
            be_on = False
            res = 0.0

            lim = min(i + 13, fin)
            for j in range(i + 1, lim):
                hi, lo = highs[j], lows[j]
                if lado == 1:
                    if be_trig is not None and hi >= be_trig:
                        be_on = True
                        if entry > sl:
                            sl = entry
                    if lo <= sl:
                        res = 0.0 if (be_on and sl >= entry) else -1.0
                        break
                    if hi >= tp:
                        res = tp_r
                        break
                else:
                    if be_trig is not None and lo <= be_trig:
                        be_on = True
                        if entry < sl:
                            sl = entry
                    if hi >= sl:
                        res = 0.0 if (be_on and sl <= entry) else -1.0
                        break
                    if lo <= tp:
                        res = tp_r
                        break
            r_dia += res
        res_dia[fechas[ini]] = max(FRENO_R, min(TOPE_R, r_dia))
    return res_dia

def mc_metricas(serie_r: pd.Series):
    pnl = serie_r * R_USD
    eq = pnl.cumsum()
    dd = (eq - eq.cummax()).min() if len(eq) else 0.0
    rng = np.random.default_rng(42)
    vals = serie_r.to_numpy()
    pasan = sobreviven = 0
    if len(vals):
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

cfgs = [(None, 1.5), (None, 2.0), (None, 2.5), (1.0, 2.0), (1.5, 2.0)]

for pref in ["XAUUSD", "USTEC"]:
    archivos = sorted(DATA_DIR.glob(f"{pref}_202[0-6]_5m.csv"))
    print(f"\n=== {pref} 5m ({len(archivos)} archivos · 07:00-12:00 NY) ===")
    if not archivos:
        print("Sin archivos.")
        continue

    series_por_cfg = {cfg: {} for cfg in cfgs}
    for p in archivos:
        df_yr = cargar_anio_5m(p)
        for cfg in cfgs:
            series_por_cfg[cfg].update(simular_df(df_yr, cfg[0], cfg[1]))
        del df_yr

    print(f"{'BE':>5s} | {'TP':>4s} | {'Dias':>4s} | {'PnL_7y':>10s} | {'DD_max':>10s} | {'Pass':>6s} | {'EOD_OK':>6s}")
    print("-" * 64)
    for cfg in cfgs:
        s = pd.Series(series_por_cfg[cfg]).sort_index()
        pnl, dd, p, eod = mc_metricas(s)
        be_lbl = "OFF" if cfg[0] is None else f"{cfg[0]:.1f}R"
        print(f"{be_lbl:>5s} | {cfg[1]:3.1f}R | {len(s):4d} | ${pnl:9.2f} | ${dd:9.2f} | {p:5.1f}% | {eod:5.1f}%")
