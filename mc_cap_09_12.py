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


def apply_daily_cap(df: pd.DataFrame, cap_r: float | None) -> np.ndarray:
    if cap_r is None:
        return df["r"].to_numpy(dtype=float)
    kept = []
    for _, g in df.groupby("date_ny", sort=True):
        day_r = 0.0
        for val in g["r"]:
            if day_r <= -abs(cap_r):
                break
            kept.append(float(val))
            day_r += float(val)
    return np.array(kept, dtype=float)


def mc_stats(r: np.ndarray, sims: int, risk: float, max_dd_pct: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    limit_r = -(max_dd_pct / risk)
    dds = np.empty(sims, dtype=float)
    breaches = 0
    for i in range(sims):
        s = rng.choice(r, size=len(r), replace=True)
        c = np.cumsum(s)
        dd = float((c - np.maximum.accumulate(c)).min())
        dds[i] = dd
        if dd <= limit_r:
            breaches += 1
    return {
        "n": len(r),
        "sum": float(r.sum()),
        "p95": float(np.percentile(dds, 5)),
        "p99": float(np.percentile(dds, 1)),
        "breach_pct": breaches / sims * 100.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", type=float, default=0.0025)
    ap.add_argument("--max-dd-pct", type=float, default=0.10)
    ap.add_argument("--sims", type=int, default=2000)
    args = ap.parse_args()

    df = pd.read_csv(find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    h = df["op_ny"].dt.hour
    df["date_ny"] = df["op_ny"].dt.date

    am = df[(df["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)].sort_values("op_ny").reset_index(drop=True)

    for label, cap in [("SIN TOPE", None), ("CAP -1.0R", 1.0)]:
        arr = apply_daily_cap(am, cap)
        st = mc_stats(arr, args.sims, args.risk, args.max_dd_pct)
        print(
            f"{label:9s} | n={st['n']:4d} | R={st['sum']:+7.2f} | "
            f"MC p95={st['p95']:6.2f}R | MC p99={st['p99']:6.2f}R | "
            f"Prob(DD<=-{args.max_dd_pct*100:.0f}%@{args.risk*100:.2f}%)={st['breach_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
