import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def find_csv() -> Path:
    for p in [
        Path.home() / "datos_backtest" / "operaciones_backtest_turbo.csv",
        Path("operaciones_backtest_turbo.csv"),
        Path.home() / "operaciones_backtest_turbo.csv",
        Path("/sdcard/Download/operaciones_backtest_turbo.csv"),
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontro operaciones_backtest_turbo.csv")


def calc_metrics(r: np.ndarray) -> tuple[int, float, float, float, float]:
    if len(r) == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    cum = np.cumsum(r)
    dd = float((cum - np.maximum.accumulate(cum)).min())
    return len(r), float(r.sum()), float(r.mean()), float((r > 0).mean() * 100), dd


def apply_daily_cap(df: pd.DataFrame, daily_cap_r: float | None) -> np.ndarray:
    if daily_cap_r is None:
        return df["r"].to_numpy()
    kept = []
    for _, g in df.groupby("date_ny", sort=True):
        day_r = 0.0
        for val in g["r"]:
            if day_r <= -abs(daily_cap_r):
                break
            kept.append(val)
            day_r += float(val)
    return np.array(kept, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0])
    args = ap.parse_args()

    df = pd.read_csv(find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    df["hour_ny"] = df["op_ny"].dt.hour
    df["date_ny"] = df["op_ny"].dt.date

    am = df[(df["mod"] == "ATR_CVD") & (df["hour_ny"] >= 9) & (df["hour_ny"] < 12)].copy()
    am = am.sort_values("op_ny").reset_index(drop=True)

    n0, tot0, avg0, wr0, dd0 = calc_metrics(apply_daily_cap(am, None))
    print(f"SIN TOPE  | n={n0:4d} | R={tot0:+7.2f} | avg={avg0:+.3f}R | WR={wr0:5.2f}% | MaxDD={dd0:6.2f}R")

    for cap in args.caps:
        arr = apply_daily_cap(am, cap)
        n, tot, avg, wr, dd = calc_metrics(arr)
        print(f"CAP -{cap:.1f}R | n={n:4d} | R={tot:+7.2f} | avg={avg:+.3f}R | WR={wr:5.2f}% | MaxDD={dd:6.2f}R")


if __name__ == "__main__":
    main()
