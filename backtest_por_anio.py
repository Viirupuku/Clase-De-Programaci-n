from pathlib import Path
import pandas as pd


def find_csv() -> Path:
    for p in [
        Path.home() / "datos_backtest" / "operaciones_backtest_turbo.csv",
        Path("operaciones_backtest_turbo.csv"),
        Path("/sdcard/Download/operaciones_backtest_turbo.csv"),
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontro operaciones_backtest_turbo.csv")


def main() -> None:
    df = pd.read_csv(find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    df["anio"] = df["op_ny"].dt.year
    h = df["op_ny"].dt.hour

    am = df[(df["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)].copy()
    am["r"] = pd.to_numeric(am["r"], errors="coerce")
    am = am.dropna(subset=["r", "anio"])

    print("=== BACKTEST POR AÑO | ATR_CVD (NY 09:00-12:00) | $100 USD, 1R=2% ($2.00) ===")
    print(f"{'Año':<6} {'Trades':>6} {'Win%':>6} {'SumR':>8} {'AvgR':>8} | {'0.00R %':>8} {'0.10R %':>8} {'0.15R %':>8}")
    print("-" * 74)

    for anio, g in am.groupby("anio"):
        n = len(g)
        wr = (g["r"] > 0).mean() * 100.0
        sum_r = g["r"].sum()
        avg_r = g["r"].mean()
        ret_00 = (sum_r * 2.0) # con 1R=$2 sobre $100, cada 1R = +2%
        ret_10 = ((g["r"] - 0.10).sum() * 2.0)
        ret_15 = ((g["r"] - 0.15).sum() * 2.0)
        print(
            f"{int(anio):<6d} {n:>6d} {wr:>5.1f}% {sum_r:>+8.2f} {avg_r:>+8.3f} | "
            f"{ret_00:>+7.1f}% {ret_10:>+7.1f}% {ret_15:>+7.1f}%"
        )

    print("-" * 74)
    tot_n = len(am)
    tot_sum = am["r"].sum()
    print(
        f"{'TOTAL':<6s} {tot_n:>6d} {(am['r']>0).mean()*100:>5.1f}% {tot_sum:>+8.2f} {am['r'].mean():>+8.3f} | "
        f"{tot_sum*2.0:>+7.1f}% {(am['r']-0.10).sum()*2.0:>+7.1f}% {(am['r']-0.15).sum()*2.0:>+7.1f}%"
    )


if __name__ == "__main__":
    main()
