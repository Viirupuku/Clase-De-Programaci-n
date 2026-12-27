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


def mc_stats(r: np.ndarray, sims: int, risk: float, max_dd_pct: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(r)
    thresh = -max_dd_pct / risk
    breach = 0
    p95_list = np.empty(sims)
    p99_list = np.empty(sims)
    for i in range(sims):
        sample = rng.choice(r, size=n, replace=True)
        cum = np.cumsum(sample)
        dd = (cum - np.maximum.accumulate(cum)).min()
        p95_list[i] = np.percentile(cum, 5)
        p99_list[i] = np.percentile(cum, 1)
        if dd <= thresh:
            breach += 1
    cum_base = np.cumsum(r)
    dd_base = float((cum_base - np.maximum.accumulate(cum_base)).min())
    return {
        "n": n,
        "sum": float(r.sum()),
        "dd": dd_base,
        "p95": float(np.percentile(p95_list, 5)),
        "p99": float(np.percentile(p99_list, 1)),
        "breach_pct": breach * 100.0 / sims,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emas", nargs="+", type=int, default=[50, 100, 200])
    ap.add_argument("--tol-minutes", type=int, default=15)
    ap.add_argument("--risk", type=float, default=0.0025)
    ap.add_argument("--max-dd-pct", type=float, default=0.10)
    ap.add_argument("--sims", type=int, default=2000)
    args = ap.parse_args()

    trades = pd.read_csv(find_trades_csv())
    trades["op_ny"] = pd.to_datetime(trades["op"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    h = trades["op_ny"].dt.hour
    am = trades[(trades["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)].copy().sort_values("op_ny")

    bars_by_sym = {}
    for sym, g in am.groupby("sym"):
        years = sorted(g["op_ny"].dt.year.dropna().unique())
        parts = [b for y in years if (b := load_cached_bars(str(sym), int(y))) is not None]
        if not parts:
            continue
        bars = pd.concat(parts, ignore_index=True).drop_duplicates("dt_utc", keep="last").sort_values("dt_utc")
        bars["dt_ny"] = bars["dt_utc"].dt.tz_convert("America/New_York")
        bars_by_sym[str(sym)] = bars

    base_parts = []
    for sym, g in am.groupby("sym"):
        bars = bars_by_sym.get(str(sym))
        if bars is None:
            continue
        merged = pd.merge_asof(
            g.sort_values("op_ny"),
            bars[["dt_ny", "close"]].sort_values("dt_ny"),
            left_on="op_ny",
            right_on="dt_ny",
            direction="backward",
            tolerance=pd.Timedelta(minutes=args.tol_minutes),
        )
        base_parts.append(merged)

    base_df = pd.concat(base_parts, ignore_index=True).dropna(subset=["close"])
    base_arr = base_df["r"].to_numpy(dtype=float)
    st_base = mc_stats(base_arr, args.sims, args.risk, args.max_dd_pct, 42)
    print(
        f"{'BASE 09-12':11s} | n={st_base['n']:4d} | R={st_base['sum']:+7.2f} | DD={st_base['dd']:6.2f}R | "
        f"MC p95={st_base['p95']:6.2f}R | MC p99={st_base['p99']:6.2f}R | "
        f"Prob(DD<=-{args.max_dd_pct*100:.0f}%@{args.risk*100:.2f}%)={st_base['breach_pct']:.2f}%"
    )

    for ema in args.emas:
        parts = []
        for sym, g in am.groupby("sym"):
            bars = bars_by_sym.get(str(sym))
            if bars is None:
                continue
            b = bars[["dt_ny", "close"]].copy()
            b["ema"] = b["close"].ewm(span=ema, adjust=False).mean()
            merged = pd.merge_asof(
                g.sort_values("op_ny"),
                b.sort_values("dt_ny"),
                left_on="op_ny",
                right_on="dt_ny",
                direction="backward",
                tolerance=pd.Timedelta(minutes=args.tol_minutes),
            )
            parts.append(merged)
        m = pd.concat(parts, ignore_index=True).dropna(subset=["close", "ema"])
        arr = m[m["close"] >= m["ema"]]["r"].to_numpy(dtype=float)
        st = mc_stats(arr, args.sims, args.risk, args.max_dd_pct, 42)
        label = f"EMA>={ema}"
        print(
            f"{label:11s} | n={st['n']:4d} | R={st['sum']:+7.2f} | DD={st['dd']:6.2f}R | "
            f"MC p95={st['p95']:6.2f}R | MC p99={st['p99']:6.2f}R | "
            f"Prob(DD<=-{args.max_dd_pct*100:.0f}%@{args.risk*100:.2f}%)={st['breach_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
