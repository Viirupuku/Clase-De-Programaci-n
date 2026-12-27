from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path.home() / "datos_backtest"
TRADES_CSV = DATA_DIR / "operaciones_backtest_turbo.csv"


def load_candles_with_ema(sym: str, year: int) -> pd.DataFrame | None:
    p = DATA_DIR / f"{sym}_{year}_5m.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p, usecols=["Timestamp", "Close", "Spread"])
    c["ts"] = pd.to_datetime(c["Timestamp"], errors="coerce", utc=True)
    c = c.dropna(subset=["ts", "Close"]).sort_values("ts").drop_duplicates("ts")
    c["ema100"] = c["Close"].ewm(span=100, adjust=False).mean()
    c["ema_ok"] = c["Close"] >= c["ema100"]
    return c[["ts", "Close", "ema100", "ema_ok", "Spread"]]


def main() -> None:
    df = pd.read_csv(TRADES_CSV)
    df = df[df["mod"] == "ATR_CVD"].copy()
    df["op_ts"] = pd.to_datetime(df["op"], errors="coerce", utc=True)
    df["r"] = pd.to_numeric(df["r"], errors="coerce")
    df = df.dropna(subset=["op_ts", "r", "year"])

    # Ventana NY 09:00-12:00 (-05:00)
    op_ny = df["op_ts"].dt.tz_convert("America/New_York")
    df = df[(op_ny.dt.hour >= 9) & (op_ny.dt.hour < 12)].copy()
    df["op_ts"] = df["op_ts"].dt.floor("5min")

    merged_parts = []
    for (sym, year), g in df.groupby(["sym", "year"]):
        candles = load_candles_with_ema(str(sym), int(year))
        if candles is None:
            continue
        m = pd.merge_asof(
            g.sort_values("op_ts"),
            candles.sort_values("ts"),
            left_on="op_ts",
            right_on="ts",
            direction="backward",
            tolerance=pd.Timedelta("5min"),
        )
        merged_parts.append(m)

    full = pd.concat(merged_parts, ignore_index=True)
    ema = full[full["ema_ok"] == True].copy()

    print("=== BACKTEST POR AÑO | ATR_CVD + EMA>=100 (NY 09-12) | $100 USD, 1R=2% ($2) ===")
    print(f"{'Año':<6} {'Trades':>6} {'Win%':>6} {'SumR':>8} {'AvgR':>8} | {'0.00R %':>8} {'0.10R %':>8} {'SprAvg':>7}")
    print("-" * 74)

    for anio, g in ema.groupby("year"):
        n = len(g)
        wr = (g["r"] > 0).mean() * 100.0
        sum_r = g["r"].sum()
        avg_r = g["r"].mean()
        spr_avg = pd.to_numeric(g["Spread"], errors="coerce").mean()
        print(
            f"{int(anio):<6d} {n:>6d} {wr:>5.1f}% {sum_r:>+8.2f} {avg_r:>+8.3f} | "
            f"{sum_r*2.0:>+7.1f}% {(g['r']-0.10).sum()*2.0:>+7.1f}% {spr_avg:>7.3f}"
        )

    print("-" * 74)
    tot_n = len(ema)
    tot_sum = ema["r"].sum()
    print(
        f"{'TOTAL':<6s} {tot_n:>6d} {(ema['r']>0).mean()*100:>5.1f}% {tot_sum:>+8.2f} {ema['r'].mean():>+8.3f} | "
        f"{tot_sum*2.0:>+7.1f}% {(ema['r']-0.10).sum()*2.0:>+7.1f}% "
        f"{pd.to_numeric(ema['Spread'], errors='coerce').mean():>7.3f}"
    )


if __name__ == "__main__":
    main()
