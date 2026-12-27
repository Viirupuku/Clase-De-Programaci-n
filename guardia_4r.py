import argparse
import pandas as pd


def simular_freno_diario(trades_csv: str, tope_r: float = -4.0) -> pd.DataFrame:
    df = pd.read_csv(trades_csv)
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    df["fecha_ny"] = df["op_ny"].dt.date
    df["r"] = pd.to_numeric(df["r"], errors="coerce").fillna(0.0)
    df = df.sort_values("op_ny")

    filas = []
    for fecha, grp in df.groupby("fecha_ny"):
        acum = 0.0
        tomados = 0
        bloqueados = 0
        for r_val in grp["r"]:
            if acum <= tope_r:
                bloqueados += 1
                continue
            acum += float(r_val)
            tomados += 1
            if acum <= tope_r:
                acum = max(acum, tope_r)
        filas.append({
            "fecha_ny": fecha,
            "trades_tomados": tomados,
            "trades_bloqueados": bloqueados,
            "r_dia_con_freno": round(acum, 2),
            "r_dia_sin_freno": round(float(grp["r"].sum()), 2),
        })
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="operaciones_backtest_turbo.csv")
    ap.add_argument("--tope-r", type=float, default=-4.0)
    ap.add_argument("--out", default="auditoria_freno_4r.csv")
    args = ap.parse_args()

    res = simular_freno_diario(args.csv, args.tope_r)
    res.to_csv(args.out, index=False)
    print("Días con freno activado:", int((res["trades_bloqueados"] > 0).sum()))
    print("Total R con freno:", round(float(res["r_dia_con_freno"].sum()), 2))
    print("Total R sin freno:", round(float(res["r_dia_sin_freno"].sum()), 2))


if __name__ == "__main__":
    main()
