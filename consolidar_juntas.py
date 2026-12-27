import os
import pandas as pd

ACTIVOS = ("XAUUSD", "USTEC", "US30", "US500")


def cargar_activo(base_dir: str, sym: str) -> pd.DataFrame:
    ruta = os.path.join(base_dir, f"juntas_{sym.lower()}.csv")
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existe {ruta}")
    df = pd.read_csv(ruta)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    for col in ("sesgo_r", "atr_r", "juntas_r"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df[["year", "sesgo_r", "atr_r", "juntas_r"]].rename(columns={
        "sesgo_r": f"{sym}_sesgo_r",
        "atr_r": f"{sym}_atr_r",
        "juntas_r": f"{sym}_r",
    })


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    frames = [cargar_activo(base_dir, sym) for sym in ACTIVOS]

    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="year", how="outer")

    merged = merged.sort_values("year").fillna(0.0)
    merged["total_sesgo_r"] = sum(merged[f"{s}_sesgo_r"] for s in ACTIVOS)
    merged["total_atr_r"] = sum(merged[f"{s}_atr_r"] for s in ACTIVOS)
    merged["total_r"] = sum(merged[f"{s}_r"] for s in ACTIVOS)

    for r_pct in (0.5, 1.0, 2.0):
        tag = str(r_pct).replace(".", "_")
        merged[f"pct_riesgo_{tag}"] = merged["total_r"] * r_pct

    out_csv = os.path.join(base_dir, "consolidado_juntas_2r.csv")
    merged.to_csv(out_csv, index=False)

    cols_resumen = ["year"] + [f"{s}_r" for s in ACTIVOS] + ["total_r", "pct_riesgo_0_5", "pct_riesgo_1_0"]
    print(merged[cols_resumen].round(2).to_string(index=False))
    print("\nTOTALES:", {
        "sesgo_r": round(float(merged["total_sesgo_r"].sum()), 2),
        "atr_r": round(float(merged["total_atr_r"].sum()), 2),
        "total_r": round(float(merged["total_r"].sum()), 2),
        "pct_0.5": round(float(merged["pct_riesgo_0_5"].sum()), 2),
        "pct_1.0": round(float(merged["pct_riesgo_1_0"].sum()), 2),
        "pct_2.0": round(float(merged["pct_riesgo_2_0"].sum()), 2),
    })


if __name__ == "__main__":
    main()
