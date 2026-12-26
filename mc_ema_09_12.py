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


def load_bars_for_sym_year(sym: str, year: int) -> pd.DataFrame | None:
    base = Path.home() / "datos_backtest"
    cached = base / "cache_5m" / f"Exness_{sym}_Raw_Spread_{year}_5m.csv.gz"
    if cached.exists():
        df = pd.read_csv(cached, compression="gzip")
        df["dt_utc"] = pd.to_datetime(df["dt_utc"], utc=True, errors="coerce")
        return df.dropna(subset=["dt_utc", "close"]).sort_values("dt_utc")
    raw = base / f"Exness_{sym}_Raw_Spread_{year}.csv"
    if not raw.exists():
        return None
    sep = ";" if ";" in raw.open("r", encoding="utf-8", errors="ignore").readline() else ","
    cols = [c.strip().strip('"') for c in raw.open("r", encoding="utf-8", errors="ignore").readline().split(sep)]
    low = {c.lower(): c for c in cols}
    t_col = next((low[k] for k in ("timestamp", "time", "datetime", "date") if k in low), cols[0])
    p_col = next((low[k] for k in ("bid", "close", "price", "c") if k in low), cols[1])
    buckets = []
    for ch in pd.read_csv(raw, sep=sep, usecols=[t_col, p_col], chunksize=1_000_000, low_memory=False):
        dt = pd.to_datetime(ch[t_col], utc=True, errors="coerce")
        px = pd.to_numeric(ch[p_col], errors="coerce")
        ok = dt.notna() & px.notna()
        if ok.any():
            sub = pd.DataFrame({"dt_utc": dt[ok].dt.floor("5min"), "px": px[ok].to_numpy(dtype=float)})
            buckets.append(sub.groupby("dt_utc", as_index=False).agg(close=("px", "last"), ticks=("px", "count")))
    if not buckets:
        return None
    return pd.concat(buckets, ignore_index=True).groupby("dt_utc", as_index=False).agg(
        close=("close", "last"), ticks=("ticks", "sum")
    ).sort_values("dt_utc")


def mc_stats(r: np.ndarray, sims: int, risk: float, max_dd_pct: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(r)
    breach = 0
    p95_list = np.empty(sims)
    p99_list = np.empty(sims)
    thresh = -max_dd_pct / risk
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
    ap.add_argument("--ema", type=int, default=200)
    ap.add_argument("--tol-minutes", type=int, default=15)
    ap.add_argument("--risk", type=float, default=0.0025)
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
        bars_list = [b for y in years if (b := load_bars_for_sym_year(str(sym), int(y))) is not None]
        if not bars_list:
            continue
        bars = pd.concat(bars_list, ignore_index=True).drop_duplicates("dt_utc", keep="last").sort_values("dt_utc")
        bars["dt_ny"] = bars["dt_utc"].dt.tz_convert("America/New_York")
        bars["ema"] = bars["close"].ewm(span=args.ema, adjust=False).mean()
        day = bars["dt_ny"].dt.date
        ticks = bars["ticks"].clip(lower=1)
        bars["vwap"] = (bars["close"] * ticks).groupby(day).cumsum() / ticks.groupby(day).cumsum()
        merged = pd.merge_asof(
            g.sort_values("op_ny"),
            bars[["dt_ny", "close", "ema", "vwap"]].sort_values("dt_ny"),
            left_on="op_ny",
            right_on="dt_ny",
            direction="backward",
            tolerance=pd.Timedelta(minutes=args.tol_minutes),
        )
        parts.append(merged)

    m = pd.concat(parts, ignore_index=True).dropna(subset=["close", "ema", "vwap"])
    sets = {
        "BASE 09-12": m["r"].to_numpy(dtype=float),
        f"EMA>={args.ema}": m[m["close"] >= m["ema"]]["r"].to_numpy(dtype=float),
        "VWAP>=": m[m["close"] >= m["vwap"]]["r"].to_numpy(dtype=float),
    }
    for label, arr in sets.items():
        st = mc_stats(arr, args.sims, args.risk, args.max_dd_pct, 42)
        print(
            f"{label:11s} | n={st['n']:4d} | R={st['sum']:+7.2f} | DD={st['dd']:6.2f}R | "
            f"MC p95={st['p95']:6.2f}R | MC p99={st['p99']:6.2f}R | "
            f"Prob(DD<=-{args.max_dd_pct*100:.0f}%@{args.risk*100:.2f}%)={st['breach_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
