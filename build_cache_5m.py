import argparse
from pathlib import Path
import pandas as pd


def detect_sep_and_cols(path: Path) -> tuple[str, str, str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip()
    sep = ";" if ";" in header else ","
    cols = [c.strip().strip('"') for c in header.split(sep)]
    low = {c.lower(): c for c in cols}
    t_col = next((low[k] for k in ("timestamp", "time", "datetime", "date") if k in low), cols[0])
    p_col = next((low[k] for k in ("bid", "close", "price", "c") if k in low), cols[1] if len(cols) > 1 else cols[0])
    return sep, t_col, p_col


def resample_raw_to_5m(path: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    sep, t_col, p_col = detect_sep_and_cols(path)
    buckets = []
    for ch in pd.read_csv(path, sep=sep, usecols=[t_col, p_col], chunksize=chunksize, low_memory=False):
        dt = pd.to_datetime(ch[t_col], utc=True, errors="coerce")
        px = pd.to_numeric(ch[p_col], errors="coerce")
        ok = dt.notna() & px.notna()
        if not ok.any():
            continue
        sub = pd.DataFrame({"dt": dt[ok].dt.floor("5min"), "px": px[ok].to_numpy(dtype=float)})
        agg = sub.groupby("dt", as_index=False).agg(close=("px", "last"), ticks=("px", "count"))
        buckets.append(agg)
    if not buckets:
        return pd.DataFrame(columns=["dt_utc", "close", "ticks"])
    bars = pd.concat(buckets, ignore_index=True).groupby("dt", as_index=False).agg(
        close=("close", "last"), ticks=("ticks", "sum")
    )
    bars = bars.rename(columns={"dt": "dt_utc"}).sort_values("dt_utc")
    return bars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunksize", type=int, default=1_000_000)
    ap.add_argument("--syms", nargs="+", default=["USTEC", "XAUUSD"])
    args = ap.parse_args()

    base = Path.home() / "datos_backtest"
    out_dir = base / "cache_5m"
    out_dir.mkdir(parents=True, exist_ok=True)

    for sym in args.syms:
        files = sorted(base.glob(f"Exness_{sym}_Raw_Spread_*.csv"))
        for f in files:
            out = out_dir / f"{f.stem}_5m.csv.gz"
            if out.exists():
                print(f"CACHE OK: {out.name}")
                continue
            print(f"Cacheando {f.name} -> {out.name}...")
            bars = resample_raw_to_5m(f, chunksize=args.chunksize)
            bars.to_csv(out, index=False, compression="gzip")


if __name__ == "__main__":
    main()
