import argparse
import numpy as np
import pandas as pd


def normalizar_df(path: str, nombre: str, col_fecha="fecha_ny", col_r="r", col_activo="activo") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.copy()
    if col_fecha not in df.columns:
        raise ValueError(f"[{nombre}] Falta columna fecha '{col_fecha}'. Columnas: {list(df.columns)}")
    if col_r not in df.columns:
        raise ValueError(f"[{nombre}] Falta columna R '{col_r}'. Columnas: {list(df.columns)}")

    out = pd.DataFrame({
        "fecha_ny": pd.to_datetime(df[col_fecha]).dt.normalize(),
        "r": pd.to_numeric(df[col_r], errors="coerce"),
        "activo": df[col_activo].astype(str).str.upper() if col_activo in df.columns else "XAUUSD",
        "estrategia": nombre,
    }).dropna(subset=["fecha_ny", "r"])
    return out


def metricas(serie_r: pd.Series, fechas: pd.Series) -> dict:
    if serie_r.empty:
        return {"n": 0, "win_%": 0.0, "exp_r": 0.0, "total_r": 0.0, "dd_dia_r": 0.0, "ret_dd": 0.0}
    tmp = pd.DataFrame({"fecha_ny": fechas, "r": serie_r})
    curva_dia = tmp.groupby("fecha_ny")["r"].sum().cumsum()
    dd_dia = float((curva_dia - curva_dia.cummax()).min())
    tot = float(serie_r.sum())
    return {
        "n": int(len(serie_r)),
        "win_%": round(float((serie_r > 0).mean() * 100.0), 2),
        "exp_r": round(float(serie_r.mean()), 4),
        "total_r": round(tot, 2),
        "dd_dia_r": round(dd_dia, 2),
        "ret_dd": round(tot / abs(dd_dia), 2) if dd_dia < 0 else np.inf,
    }


def combinar(df_sesgo: pd.DataFrame, df_atr: pd.DataFrame, peso_sesgo=1.0, peso_atr=0.5, sin_solape_xau=False, tope_r_dia=None):
    a = df_sesgo.copy()
    b = df_atr.copy()
    a["r_pond"] = a["r"] * float(peso_sesgo)
    b["r_pond"] = b["r"] * float(peso_atr)

    if sin_solape_xau:
        dias_xau_sesgo = set(a.loc[a["activo"].str.startswith("XAU"), "fecha_ny"])
        b = b[~(b["activo"].str.startswith("XAU") & b["fecha_ny"].isin(dias_xau_sesgo))].copy()

    comb = pd.concat([a, b], ignore_index=True).sort_values(["fecha_ny", "estrategia"]).reset_index(drop=True)

    if tope_r_dia is not None and not comb.empty:
        diario = comb.groupby("fecha_ny")["r_pond"].transform("sum")
        factor = np.where(diario.abs() > tope_r_dia, tope_r_dia / diario.abs().replace(0, np.nan), 1.0)
        comb["r_ef"] = comb["r_pond"] * np.nan_to_num(factor, nan=1.0)
    else:
        comb["r_ef"] = comb["r_pond"]

    m = metricas(comb["r_ef"], comb["fecha_ny"])
    dias_solape = len(set(a["fecha_ny"]) & set(b["fecha_ny"]))
    m["dias_solape"] = dias_solape
    return m, comb


def main():
    p = argparse.ArgumentParser(description="Combina SESGO_159 vs ATR_CVD + EMA 100 (XAUUSDc)")
    p.add_argument("--sesgo-csv", required=True, help="CSV con trades de SESGO_159")
    p.add_argument("--atr-csv", required=True, help="CSV con trades de ATR_CVD + EMA 100")
    p.add_argument("--col-fecha-s", default="fecha_ny")
    p.add_argument("--col-r-s", default="r")
    p.add_argument("--col-fecha-a", default="fecha_ny")
    p.add_argument("--col-r-a", default="r")
    p.add_argument("--tope-r-dia", type=float, default=None)
    p.add_argument("--sin-solape-xau", action="store_true")
    args = p.parse_args()

    df_s = normalizar_df(args.sesgo_csv, "SESGO_159", args.col_fecha_s, args.col_r_s)
    df_a = normalizar_df(args.atr_csv, "ATR_CVD_EMA100", args.col_fecha_a, args.col_r_a)

    print("=== INDIVIDUALES ===")
    print("SESGO_159      :", metricas(df_s["r"], df_s["fecha_ny"]))
    print("ATR_CVD_EMA100 :", metricas(df_a["r"], df_a["fecha_ny"]))

    print("\n=== COMBINADA (peso SESGO_159 = 1.0R) ===")
    filas = []
    for p_atr in (0.0, 0.25, 0.5, 0.75, 1.0):
        m, _ = combinar(df_s, df_a, peso_sesgo=1.0, peso_atr=p_atr, sin_solape_xau=args.sin_solape_xau, tope_r_dia=args.tope_r_dia)
        filas.append({"peso_atr_cvd": p_atr, **m})
    print(pd.DataFrame(filas).to_string(index=False))


if __name__ == "__main__":
    main()
