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


def mc_risk_stats(r: np.ndarray, sims: int, risk: float, max_dd_pct: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(r)
    breach = 0
    dd_pct_sims = np.empty(sims)
    end_pct_sims = np.empty(sims)

    for i in range(sims):
        sample = rng.choice(r, size=n, replace=True) * risk
        cum = np.cumsum(sample)
        dd = (cum - np.maximum.accumulate(cum)).min()
        dd_pct_sims[i] = dd
        end_pct_sims[i] = cum[-1]
        if dd <= -max_dd_pct:
            breach += 1

    cum_base = np.cumsum(r * risk)
    dd_base = float((cum_base - np.maximum.accumulate(cum_base)).min())
    return {
        "n": n,
        "end_pct": float(cum_base[-1] * 100.0),
        "dd_pct": dd_base * 100.0,
        "p95_pct": float(np.percentile(end_pct_sims, 5) * 100.0),
        "p99_dd_pct": float(np.percentile(dd_pct_sims, 1) * 100.0),
        "breach_pct": breach * 100.0 / sims,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", type=int, default=100)
    ap.add_argument("--tol-minutes", type=int, default=15)
    ap.add_argument("--max-dd-pct", type=float, default=0.10)
    ap.add_argument("--sims", type=int, default=2000)
    args = ap.parse_args()

    trades = pd.read_csv(find_trades_csv())
    trades["op_ny"] = pd.to_datetime(trades["op"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    h = trades["op_ny"].dt.hour
    am = trades[(trades["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)].copy().sort_values("op_ny")

    parts = []
    for sym, g in am.groupby("sym"):
        years = sorted(g["op_ny"].dt.year.dropna().unique())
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
    base_r = m["r"].to_numpy(dtype=float)
    ema_r = m[m["close"] >= m["ema"]]["r"].to_numpy(dtype=float)

    scenarios = [
        ("BASE 09-12", base_r, 0.0025),
        (f"EMA>={args.ema}", ema_r, 0.0025),
        (f"EMA>={args.ema}", ema_r, 0.0028),
        (f"EMA>={args.ema}", ema_r, 0.0030),
        (f"EMA>={args.ema}", ema_r, 0.0035),
    ]

    for label, arr, risk in scenarios:
        st = mc_risk_stats(arr, args.sims, risk, args.max_dd_pct, 42)
        print(
            f"{label:11s} @ {risk*100:.2f}% | n={st['n']:4d} | Ret={st['end_pct']:+6.2f}% | "
            f"DD={st['dd_pct']:6.2f}% | MC p99 DD={st['p99_dd_pct']:6.2f}% | "
            f"Prob(DD<=-{args.max_dd_pct*100:.0f}%)={st['breach_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
