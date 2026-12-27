import argparse
import glob
import os
import numpy as np
import pandas as pd

import audit_159
import audit_atr_cvd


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
        for yr, grp in trades.groupby("year"):
            r_yr = pd.to_numeric(grp["r"], errors="coerce").dropna()
            filas.append({
                "year": int(yr),
                "sesgo_n": int(len(r_yr)),
                "sesgo_r": float(r_yr.sum()),
            })
    return pd.DataFrame(filas).sort_values("year") if filas else pd.DataFrame(columns=["year", "sesgo_n", "sesgo_r"])


def main():
    ap = argparse.ArgumentParser(description="Backtest anual SESGO_159 + ATR_CVD a riesgo 1:1")
    ap.add_argument("--data-dir", default="/data/data/com.termux/files/home/datos_backtest")
    ap.add_argument("--sym", default="XAUUSD")
    ap.add_argument("--spread-pts", type=float, default=0.30)
    ap.add_argument("--tp-r", type=float, default=2.0)
    ap.add_argument("--h-start", type=int, default=9)
    ap.add_argument("--h-end", type=int, default=16)
    ap.add_argument("--out-csv", default="juntas_1a1_anual.csv")
    args = ap.parse_args()

    atr_df = cargar_atr_por_simbolo(args.sym, args.h_start, args.h_end)
    sesgo_df = evaluar_sesgo_anual(args.data_dir, args.sym, args.spread_pts, args.tp_r)

    sesgo_map = sesgo_df.set_index("year")["sesgo_r"].to_dict() if not sesgo_df.empty else {}
    sesgo_n_map = sesgo_df.set_index("year")["sesgo_n"].to_dict() if not sesgo_df.empty else {}
    atr_grp = atr_df.groupby("year")["r"].agg(atr_n="count", atr_r="sum")

    años = sorted(set(atr_grp.index).union(set(sesgo_map.keys())))
    filas = []
    for y in años:
        s_n = int(sesgo_n_map.get(y, 0))
        s_r = float(sesgo_map.get(y, 0.0))
        a_n = int(atr_grp.loc[y, "atr_n"]) if y in atr_grp.index else 0
        a_r = float(atr_grp.loc[y, "atr_r"]) if y in atr_grp.index else 0.0
        filas.append({
            "year": y,
            "sesgo_n": s_n,
            "sesgo_r": round(s_r, 2),
            "atr_n": a_n,
            "atr_r": round(a_r, 2),
            "juntas_r": round(s_r + a_r, 2),
        })

    out = pd.DataFrame(filas)
    curva = out["juntas_r"].cumsum()
    dd_yr = float((curva - curva.cummax()).min()) if not out.empty else 0.0
    tot_juntas = float(out["juntas_r"].sum()) if not out.empty else 0.0

    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))
    print("\nRESUMEN:", {
        "sym": args.sym,
        "sesgo_r": round(float(out["sesgo_r"].sum()), 2),
        "atr_r": round(float(out["atr_r"].sum()), 2),
        "juntas_r": round(tot_juntas, 2),
        "dd_anual_r": round(dd_yr, 2),
        "ret_dd_anual": round(tot_juntas / abs(dd_yr), 2) if dd_yr < 0 else np.inf,
        "anos_positivos": int((out["juntas_r"] > 0).sum()),
        "total_anos": int(len(out)),
    })


if __name__ == "__main__":
    main()
