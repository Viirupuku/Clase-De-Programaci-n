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
    return c[["ts", "ema_ok"]]


def main() -> None:
    df = pd.read_csv(TRADES_CSV)
    df = df[df["mod"] == "ATR_CVD"].copy()
    df["op_ts"] = pd.to_datetime(df["op"], errors="coerce", utc=True)
    df["r"] = pd.to_numeric(df["r"], errors="coerce")
    df = df.dropna(subset=["op_ts", "r", "year"])

    op_ny = df["op_ts"].dt.tz_convert("America/New_York")
    df = df[(op_ny.dt.hour >= 9) & (op_ny.dt.hour < 12)].copy()
    df["op_ts"] = df["op_ts"].dt.floor("5min")

    parts = []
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
        parts.append(m)

    full = pd.concat(parts, ignore_index=True)
    ema = full[full["ema_ok"] == True]["r"].to_numpy(dtype=float)

    # Aproximacion de tope de R si el TP se fija en cap_r (ganancias > cap_r se recortan)
    # y castigo de spread de 0.10R por trade en Exness Cent
    print("=== APROXIMACION DE TOPE R:R (ATR_CVD + EMA>=100, spread 0.10R) ===")
    for cap in (2.0, 2.5, 3.0, 3.5, 4.0, 99.0):
        capped = np.where(ema > 0, np.minimum(ema, cap), ema) - 0.10
        eq = np.cumsum(capped)
        dd = (eq - np.maximum.accumulate(eq)).min()
        label = "Sin tope" if cap > 50 else f"TP {cap:.1f}R"
        print(f"{label:<9s} | SumR={capped.sum():+7.2f} | AvgR={capped.mean():+.3f} | MaxDD={dd:+7.2f}R")


if __name__ == "__main__":
    main()
