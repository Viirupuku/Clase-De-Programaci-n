import argparse
import numpy as np
import pandas as pd

import audit_159
import audit_atr_cvd


def cargar_atr_cvd(sym: str | None = "XAUUSDc", h_start: int = 9, h_end: int = 16) -> pd.DataFrame:
    df = pd.read_csv(audit_atr_cvd.find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    df["hour_ny"] = df["op_ny"].dt.hour
    atr = df[df["mod"] == "ATR_CVD"].copy()
    if sym:
        atr = atr[atr["sym"] == sym].copy()
    atr = atr[(atr["hour_ny"] >= h_start) & (atr["hour_ny"] < h_end)].copy()
    return pd.DataFrame({
        "fecha_ny": atr["op_ny"].dt.tz_localize(None).dt.normalize(),
        "activo": atr["sym"].astype(str),
        "r": pd.to_numeric(atr["r"], errors="coerce"),
        "estrategia": "ATR_CVD_EMA100",
    }).dropna(subset=["fecha_ny", "r"])



def construir_5m_desde_raw(patron: str):
    import glob
    files = sorted(glob.glob(patron))
    if not files:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f)
        cols_low = {c.lower(): c for c in df.columns}
        ts_col = next((cols_low[k] for k in ("timestamp", "time", "datetime", "date") if k in cols_low), df.columns[0])
        ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df = df.assign(ts=ts).dropna(subset=["ts"]).set_index("ts").sort_index()
        df.index = df.index.tz_convert(audit_159.TZ_NY)
        if all(k in cols_low for k in ("open", "high", "low", "close")):
            sub = df[[cols_low["open"], cols_low["high"], cols_low["low"], cols_low["close"]]].copy()
            sub.columns = ["Open", "High", "Low", "Close"]
            frames.append(sub)
        else:
            px_col = next((cols_low[k] for k in ("bid", "mid", "price", "close", "last") if k in cols_low), None)
            if px_col is None:
                raise KeyError(f"Sin columnas OHLC ni precio en {f}: {list(df.columns)}")
            s = pd.to_numeric(df[px_col], errors="coerce").dropna()
            ohlc = s.resample("5min").ohlc().dropna()
            ohlc.columns = ["Open", "High", "Low", "Close"]
            frames.append(ohlc)
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="first")]


def cargar_sesgo_159(patron: str, activo: str, spread_pts: float, tp_r: float = 2.0) -> pd.DataFrame:
    try:
        df_5m = audit_159.load_symbol(patron)
    except KeyError:
        df_5m = construir_5m_desde_raw(patron)
    if df_5m is None:
        raise FileNotFoundError(f"No se encontraron archivos para patron={patron!r}")
    res = audit_159.eval_159_audit(df_5m, spread_pts=spread_pts, tp_r=tp_r)
    trades = pd.DataFrame(res[0] if isinstance(res, tuple) else res)
    if trades.empty:
        return pd.DataFrame(columns=["fecha_ny", "activo", "r", "estrategia"])

    col_fecha = next((c for c in ("exit_ts", "entry_ts", "ts", "fecha_ny", "date") if c in trades.columns), None)
    if col_fecha is not None:
        ts = pd.to_datetime(trades[col_fecha])
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
        fechas = ts.dt.normalize()
    elif "year" in trades.columns:
        fechas = pd.to_datetime(trades["year"].astype(int).astype(str) + "-01-02")
    else:
        raise KeyError(f"Revisa columnas devueltas por eval_159_audit: {list(trades.columns)}")

    return pd.DataFrame({
        "fecha_ny": fechas,
        "activo": activo,
        "r": pd.to_numeric(trades["r"], errors="coerce"),
        "estrategia": "SESGO_159_NY",
    }).dropna(subset=["fecha_ny", "r"])


def resumen_curva(df: pd.DataFrame, col_r: str = "r") -> dict:
    if df.empty:
        return {"n": 0, "win_%": 0.0, "exp_r": 0.0, "total_r": 0.0, "dd_dia_r": 0.0, "ret_dd": 0.0}
    diario = df.groupby("fecha_ny")[col_r].sum().cumsum()
    dd_dia = float((diario - diario.cummax()).min())
    tot = float(df[col_r].sum())
    return {
        "n": int(len(df)),
        "win_%": round(float((df[col_r] > 0).mean() * 100.0), 2),
        "exp_r": round(float(df[col_r].mean()), 4),
        "total_r": round(tot, 2),
        "dd_dia_r": round(dd_dia, 2),
        "ret_dd": round(tot / abs(dd_dia), 2) if dd_dia < 0 else np.inf,
    }


def main():
    ap = argparse.ArgumentParser(description="Combina SESGO_159_NY y ATR_CVD + EMA 100")
    ap.add_argument("--patron-sesgo", default="XAU")
    ap.add_argument("--activo-sesgo", default="XAUUSD")
    ap.add_argument("--spread-pts", type=float, default=0.30)
    ap.add_argument("--tp-r", type=float, default=2.0)
    ap.add_argument("--sym-atr", default="XAUUSDc")
    ap.add_argument("--h-start", type=int, default=9)
    ap.add_argument("--h-end", type=int, default=16)
    ap.add_argument("--peso-atr", type=float, default=0.5)
    ap.add_argument("--tope-r-dia", type=float, default=3.0)
    ap.add_argument("--sin-solape-xau", action="store_true")
    args = ap.parse_args()

    df_s = cargar_sesgo_159(args.patron_sesgo, args.activo_sesgo, args.spread_pts, args.tp_r)
    df_a = cargar_atr_cvd(args.sym_atr, args.h_start, args.h_end)

    print("SESGO_159_NY   :", resumen_curva(df_s))
    print("ATR_CVD_EMA100 :", resumen_curva(df_a))

    a = df_s.copy()
    b = df_a.copy()
    a["r_pond"] = a["r"] * 1.0
    b["r_pond"] = b["r"] * args.peso_atr

    if args.sin_solape_xau:
        dias_s = set(a["fecha_ny"])
        b = b[~b["fecha_ny"].isin(dias_s)].copy()

    comb = pd.concat([a, b], ignore_index=True).sort_values("fecha_ny")
    if args.tope_r_dia is not None and not comb.empty:
        diario = comb.groupby("fecha_ny")["r_pond"].transform("sum")
        factor = np.where(diario.abs() > args.tope_r_dia, args.tope_r_dia / diario.abs().replace(0, np.nan), 1.0)
        comb["r_ef"] = comb["r_pond"] * np.nan_to_num(factor, nan=1.0)
    else:
        comb["r_ef"] = comb["r_pond"]

    print(f"COMBINADA (1.0 + {args.peso_atr}*ATR):", resumen_curva(comb, "r_ef"))


if __name__ == "__main__":
    main()
