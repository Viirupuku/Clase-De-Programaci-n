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


def metrics(arr: np.ndarray) -> str:
    if len(arr) == 0:
        return "n=   0"
    cum = np.cumsum(arr)
    dd = float((cum - np.maximum.accumulate(cum)).min())
    wr = float((arr > 0).mean() * 100.0)
    return f"n={len(arr):4d} | R={arr.sum():+7.2f} | avg={arr.mean():+.3f}R | WR={wr:5.2f}% | MaxDD={dd:6.2f}R"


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
        return pd.DataFrame(columns=["dt_ny", "close", "ticks"])
    bars = pd.concat(buckets, ignore_index=True).groupby("dt", as_index=False).agg(
        close=("close", "last"), ticks=("ticks", "sum")
    )
    bars["dt_ny"] = bars["dt"].dt.tz_convert("America/New_York")
    return bars.sort_values("dt_ny").drop(columns=["dt"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", type=int, default=200)
    ap.add_argument("--tol-minutes", type=int, default=15)
    ap.add_argument("--chunksize", type=int, default=1_000_000)
    args = ap.parse_args()

    trades = pd.read_csv(find_trades_csv())
    trades["op_dt"] = pd.to_datetime(trades["op"], errors="coerce", utc=True)
    trades["op_ny"] = trades["op_dt"].dt.tz_convert("America/New_York")
    h = trades["op_ny"].dt.hour
    am = trades[(trades["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)].copy().sort_values("op_ny")
    print("BASE 09-12 :", metrics(am["r"].to_numpy(dtype=float)))

    base_dir = Path.home() / "datos_backtest"
    merged_parts = []

    for sym, g in am.groupby("sym"):
        years = sorted(g["op_ny"].dt.year.dropna().unique())
        bar_parts = []
        for y in years:
            f = base_dir / f"Exness_{sym}_Raw_Spread_{y}.csv"
            if not f.exists():
                print(f"AVISO: no existe {f.name}")
                continue
            print(f"Procesando {f.name} en chunks de {args.chunksize}...")
            bar_parts.append(resample_raw_to_5m(f, chunksize=args.chunksize))
        if not bar_parts:
            continue
        bars = pd.concat(bar_parts, ignore_index=True).sort_values("dt_ny").drop_duplicates("dt_ny", keep="last")
        bars["ema"] = bars["close"].ewm(span=args.ema, adjust=False).mean()
        day = bars["dt_ny"].dt.date
        pv = bars["close"] * bars["ticks"].clip(lower=1)
        bars["vwap"] = pv.groupby(day).cumsum() / bars["ticks"].clip(lower=1).groupby(day).cumsum()

        m_sym = pd.merge_asof(
            g.sort_values("op_ny"),
            bars[["dt_ny", "close", "ema", "vwap"]],
            left_on="op_ny",
            right_on="dt_ny",
            direction="backward",
            tolerance=pd.Timedelta(minutes=args.tol_minutes),
        )
        merged_parts.append(m_sym)

    if not merged_parts:
        print("No se pudo cruzar ninguna operacion.")
        return

    m = pd.concat(merged_parts, ignore_index=True).dropna(subset=["close", "ema", "vwap"])
    r_ema_up = m[m["close"] >= m["ema"]]["r"].to_numpy(dtype=float)
    r_ema_dn = m[m["close"] < m["ema"]]["r"].to_numpy(dtype=float)
    r_vwap_up = m[m["close"] >= m["vwap"]]["r"].to_numpy(dtype=float)
    r_vwap_dn = m[m["close"] < m["vwap"]]["r"].to_numpy(dtype=float)
    r_both_up = m[(m["close"] >= m["ema"]) & (m["close"] >= m["vwap"])]["r"].to_numpy(dtype=float)
    r_both_dn = m[(m["close"] < m["ema"]) & (m["close"] < m["vwap"])]["r"].to_numpy(dtype=float)

    print(f"CRUZADOS   : n={len(m):4d} (tol={args.tol_minutes}m)")
    print(f"EMA>={args.ema:<3d}   : {metrics(r_ema_up)}")
    print(f"EMA<{args.ema:<3d}    : {metrics(r_ema_dn)}")
    print(f"VWAP>=     : {metrics(r_vwap_up)}")
    print(f"VWAP<      : {metrics(r_vwap_dn)}")
    print(f"EMA&VWAP>= : {metrics(r_both_up)}")
    print(f"EMA&VWAP<  : {metrics(r_both_dn)}")


if __name__ == "__main__":
    main()
