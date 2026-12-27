from pathlib import Path
import numpy as np
import pandas as pd


def find_trades_csv() -> Path:
    for p in [
        Path.home() / "datos_backtest" / "operaciones_backtest_turbo.csv",
        Path("operaciones_backtest_turbo.csv"),
        Path("/sdcard/Download/operaciones_backtest_turbo.csv"),
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontro operaciones_backtest_turbo.csv")


def main() -> None:
    df = pd.read_csv(find_trades_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    h = df["op_ny"].dt.hour
    am = df[(df["mod"] == "ATR_CVD") & (h >= 9) & (h < 12)]
    base_r = am["r"].dropna().to_numpy(dtype=float)

    rng = np.random.default_rng(42)
    risk_usd = 2.0
    balance = 100.0
    sims = 3000

    print("=== EXNESS CENT $100 (1R=$2.00) CON TU CSV ===")
    for hc in (0.0, 0.05, 0.10, 0.15, 0.20):
        adj = base_r - hc
        finals = []
        ruin = 0
        for _ in range(sims):
            bal = balance
            for d in rng.choice(adj, size=112, replace=True):
                bal += d * risk_usd
                if bal <= 0:
                    ruin += 1
                    bal = 0.0
                    break
            finals.append(bal)
        print(
            f"Haircut {hc:.2f}R | AvgR={adj.mean():+.3f}R | "
            f"Med12m=${np.median(finals):6.2f} | Ruina={ruin/sims*100:4.1f}%"
        )


if __name__ == "__main__":
    main()
