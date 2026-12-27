import argparse
import glob
import os
import numpy as np
import pandas as pd

import audit_159
import audit_atr_cvd


def metricas_serie(r: pd.Series, years: pd.Series) -> dict:
    r = pd.to_numeric(r, errors="coerce").dropna()
    if r.empty:
        return {"n": 0, "win_%": 0.0, "exp_r": 0.0, "total_r": 0.0, "dd_yr_r": 0.0, "ret_dd": 0.0}
    curva = r.groupby(years.loc[r.index]).sum().cumsum()
    dd = float((curva - curva.cummax()).min())
    tot = float(r.sum())
    return {
        "n": int(len(r)),
        "win_%": round(float((r > 0).mean() * 100.0), 2),
        "exp_r": round(float(r.mean()), 4),
        "total_r": round(tot, 2),
        "dd_yr_r": round(dd, 2),
        "ret_dd": round(tot / abs(dd), 2) if dd < 0 else np.inf,
    }


def cargar_atr_por_simbolo(sym: str, h_start: int, h_end: int) -> pd.DataFrame:
    df = pd.read_csv(audit_atr_cvd.find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    df["hour_ny"] = df["op_ny"].dt.hour
    atr = df[(df["mod"] == "ATR_CVD") & (df["sym"] == sym)].copy()
    atr = atr[(atr["hour_ny"] >= h_start) & (atr["hour_ny"] < h_end)].copy()
    atr["year"] = pd.to_numeric(atr["year"], errors="coerce")
    if atr["year"].isna().any():
        atr["year"] = atr["op_ny"].dt.year
    atr["year"] = atr["year"].astype(int)
    atr["r"] = pd.to_numeric(atr["r"], errors="coerce")
    return atr.dropna(subset=["year", "r"])


def evaluar_sesgo_anual(data_dir: str, activo: str, spread_pts: float, tp_r: float) -> pd.DataFrame:
    patron = os.path.join(data_dir, f"{activo}_*_5m.csv")
    archivos = sorted(glob.glob(patron))
    filas = []
    for ruta in archivos:
        df_5m = audit_159.load_symbol(ruta)
        if df_5m is None or df_5m.empty:
            continue
        res = audit_159.eval_159_audit(df_5m, spread_pts=spread_pts, tp_r=tp_r)
        trades = pd.DataFrame(res[0] if isinstance(res, tuple) else res)
        if trades.empty:
            continue
        trades["year"] = pd.to_numeric(trades["year"], errors="coerce").dropna().astype(int)
        r_col = pd.to_numeric(trades["r"], errors="coerce").dropna()
        for yr, grp in trades.groupby("year"):
            r_yr = pd.to_numeric(grp["r"], errors="coerce").dropna()
            filas.append({
                "year": int(yr),
                "sesgo_n": int(len(r_yr)),
                "sesgo_r": float(r_yr.sum()),
                "sesgo_exp": float(r_yr.mean()) if len(r_yr) else 0.0,
            })
    return pd.DataFrame(filas).sort_values("year") if filas else pd.DataFrame(columns=["year", "sesgo_n", "sesgo_r", "sesgo_exp"])


def main():
    ap = argparse.ArgumentParser(description="Backtest anual hibrido SESGO_159 + ATR_CVD_EMA100")
    ap.add_argument("--data-dir", default="/data/data/com.termux/files/home/datos_backtest")
    ap.add_argument("--sym", default="XAUUSD")
    ap.add_argument("--spread-pts", type=float, default=0.30)
    ap.add_argument("--tp-r", type=float, default=2.0)
    ap.add_argument("--h-start", type=int, default=9)
    ap.add_argument("--h-end", type=int, default=16)
    ap.add_argument("--peso-atr", type=float, default=0.25)
    ap.add_argument("--boost-alineado", type=float, default=1.25, help="Multiplicador a ATR si el sesgo anual es positivo")
    ap.add_argument("--castigo-contra", type=float, default=0.50, help="Multiplicador a ATR si el sesgo anual es negativo")
    ap.add_argument("--out-csv", default="backtest_hibrido_anual.csv")
    args = ap.parse_args()

    atr_df = cargar_atr_por_simbolo(args.sym, args.h_start, args.h_end)
    sesgo_df = evaluar_sesgo_anual(args.data_dir, args.sym, args.spread_pts, args.tp_r)

    sesgo_map = sesgo_df.set_index("year")["sesgo_r"].to_dict() if not sesgo_df.empty else {}
    atr_df["factor_sesgo"] = atr_df["year"].map(
        lambda y: args.boost_alineado if sesgo_map.get(y, 0.0) > 0 else (args.castigo_contra if sesgo_map.get(y, 0.0) < 0 else 1.0)
    )
    atr_df["r_hibrido"] = atr_df["r"] * args.peso_atr * atr_df["factor_sesgo"]

    años = sorted(set(atr_df["year"]).union(set(sesgo_map.keys())))
    resumen = []
    for y in años:
        s_r = float(sesgo_map.get(y, 0.0))
        a_sub = atr_df[atr_df["year"] == y]
        a_r = float(a_sub["r"].sum())
        h_r = s_r + float(a_sub["r_hibrido"].sum())
        resumen.append({
            "year": y,
            "sesgo_r": round(s_r, 2),
            "atr_n": int(len(a_sub)),
            "atr_r": round(a_r, 2),
            "mult_sesgo": float(a_sub["factor_sesgo"].iloc[0]) if not a_sub.empty else 1.0,
            "hibrido_r": round(h_r, 2),
        })

    out = pd.DataFrame(resumen)
    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))
    print("\nTOTALES:", {
        "sesgo_r": round(float(out["sesgo_r"].sum()), 2),
        "atr_raw_r": round(float(out["atr_r"].sum()), 2),
        "hibrido_r": round(float(out["hibrido_r"].sum()), 2),
        "anos_positivos_hibrido": int((out["hibrido_r"] > 0).sum()),
        "total_anos": int(len(out)),
    })


if __name__ == "__main__":
    main()
