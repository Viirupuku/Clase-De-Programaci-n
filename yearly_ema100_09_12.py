import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def find_trades_csv() -> Path:
    for p in [
        Path.home() / "datos_backtest" / "operaciones_backtest_turbo.csv",
        Path("operaciones_backtest_turbo.csv"),
        Path.home() / "operaciones_backtest_turbo.csv",
        Path("/sdcard/Download/operaciones_backtest_turbo.csv"),
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontro operaciones_backtest_turbo.csv")


def load_cached_bars(sym: str, year: int) -> pd.DataFrame | None:
    p = Path.home() / "datos_backtest" / "cache_5m" / f"Exness_{sym}_Raw_Spread_{year}_5m.csv.gz"
    if not p.exists():
        return None
    df = pd.read_csv(p, compression="gzip")
    df["dt_utc"] = pd.to_datetime(df["dt_utc"], utc=True, errors="coerce")
    return df.dropna(subset=["dt_utc", "close"]).sort_values("dt_utc")


def stats_line(df: pd.DataFrame) -> str:
    r = df["r"].to_numpy(dtype=float)
    if len(r) == 0:
        return "n=   0"
    cum = np.cumsum(r)
    dd = float((cum - np.maximum.accumulate(cum)).min())
    wr = float((r > 0).mean() * 100.0)
    return f"n={len(r):4d} | R={r.sum():+7.2f} | avg={r.mean():+.3f}R | WR={wr:5.2f}% | MaxDD={dd:6.2f}R"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", type=int, default=100)
    ap.add_argument("--tol-minutes", type=int, default=15)
    ap.add_argument("--target-pct", type=float, default=0.08)
    args = ap.parse_args()

    trades = pd.read_csv(find_trades_csv())
    trades["op_ny"] = pd.to_datetime(trades["op"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    h = trades["op_ny"].dt.hour
    am = trades[(trades["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)].copy().sort_values("op_ny")
    am["yr"] = am["op_ny"].dt.year

    parts = []
    for sym, g in am.groupby("sym"):
        years = sorted(g["yr"].dropna().unique())
        bars_list = [b for y in years if (b := load_cached_bars(str(sym), int(y))) is not None]
        if not bars_list:
            continue
        bars = pd.concat(bars_list, ignore_index=True).drop_duplicates("dt_utc", keep="last").sort_values("dt_utc")
        bars["dt_ny"] = bars["dt_utc"].dt.tz_convert("America/New_York")
        bars["ema"] = bars["close"].ewm(span=args.ema, adjust=False).mean()
        merged = pd.merge_asof(
            g.sort_values("op_ny"),
            bars[["dt_ny", "close", "ema"]].sort_values("dt_ny"),
            left_on="op_ny",
            right_on="dt_ny",
            direction="backward",
            tolerance=pd.Timedelta(minutes=args.tol_minutes),
        )
        parts.append(merged)

    m = pd.concat(parts, ignore_index=True).dropna(subset=["close", "ema"])
    f = m[m["close"] >= m["ema"]].copy()

    print(f"=== DESGLOSE ANUAL BASE vs EMA>={args.ema} ===")
    for yr in sorted(m["yr"].unique()):
        b_yr = m[m["yr"] == yr]
        f_yr = f[f["yr"] == yr]
        print(f"{yr} | BASE : {stats_line(b_yr)}")
        print(f"{yr} | EMA  : {stats_line(f_yr)}")
        print("-" * 72)

    # Estimacion de tiempo para objetivo (ej. +8%)
    span_years = max((m["op_ny"].max() - m["op_ny"].min()).days / 365.25, 0.5)
    print(f"\n=== ESTIMACION PARA +{args.target_pct*100:.0f}% (sobre ~{span_years:.2f} anos) ===")
    for label, sub in [("BASE 09-12", m), (f"EMA>={args.ema}", f)]:
        avg_r = float(sub["r"].mean())
        r_per_month = float(sub["r"].sum()) / (span_years * 12.0)
        print(f"{label:10s} | avg={avg_r:+.3f}R/trade | ritmo={r_per_month:+.2f}R/mes")
        for risk in (0.0025, 0.0035, 0.0050):
            need_r = args.target_pct / risk
            need_trades = need_r / avg_r
            need_months = need_r / r_per_month
            print(f"   risk={risk*100:.2f}% -> meta={need_r:5.1f}R | ~{need_trades:5.0f} trades | ~{need_months:4.1f} meses")


if __name__ == "__main__":
    main()
