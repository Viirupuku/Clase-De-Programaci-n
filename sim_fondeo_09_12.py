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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--balance", type=float, default=25000.0)
    ap.add_argument("--risk", type=float, default=0.0025)
    ap.add_argument("--max-dd-pct", type=float, default=0.10)
    ap.add_argument("--sims", type=int, default=2000)
    args = ap.parse_args()

    df = pd.read_csv(find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    h = df["op_ny"].dt.hour
    r = df[(df["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)]["r"].to_numpy()

    hist_c = np.cumsum(r)
    hist_dd_r = float((hist_c - np.maximum.accumulate(hist_c)).min())

    rng = np.random.default_rng(42)
    mc_dds = []
    breaches = 0
    limit_r = -(args.max_dd_pct / args.risk)
    for _ in range(args.sims):
        s = rng.choice(r, size=len(r), replace=True)
        c = np.cumsum(s)
        dd = float((c - np.maximum.accumulate(c)).min())
        mc_dds.append(dd)
        if dd <= limit_r:
            breaches += 1

    mc_dds = np.array(mc_dds)
    r_usd = args.balance * args.risk
    p95_r = float(np.percentile(mc_dds, 5))
    print(f"Cuenta=${args.balance:,.0f} | Risk={args.risk*100:.2f}% (${r_usd:.2f}/R)")
    print(f"Neto hist: +${r.sum()*r_usd:,.0f} | DD hist: {hist_dd_r:.2f}R (${hist_dd_r*r_usd:,.0f})")
    print(f"DD MC p95: {p95_r:.2f}R (${p95_r*r_usd:,.0f}) | Prob. superar -{args.max_dd_pct*100:.1f}% DD: {breaches/args.sims*100:.2f}%")


if __name__ == "__main__":
    main()
