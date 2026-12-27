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


def sim_25k_eval_dll(
    r_arr: np.ndarray,
    risk_usd: float,
    dll: float = 600.0,
    max_loss: float = 1000.0,
    target: float = 1250.0,
    fee: float = 54.20,
    sims: int = 5000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(r_arr)
    raw_usd = r_arr * risk_usd
    capped_usd = np.minimum(raw_usd, 500.0)

    passes = 0
    dll_stops = 0
    trades_to_pass = []

    for _ in range(sims):
        bal = 0.0
        peak = 0.0
        day_pnl = 0.0
        trades_in_day = 0
        t = 0
        idxs = rng.integers(0, n, size=500)

        for idx in idxs:
            # Simula sesion NY 09-12 de hasta 3 trades o corte por DLL
            if day_pnl <= -dll or trades_in_day >= 3:
                day_pnl = 0.0
                trades_in_day = 0

            t += 1
            trades_in_day += 1
            pnl = capped_usd[idx] if raw_usd[idx] > 500.0 else raw_usd[idx]

            # Aplica tope intradia DLL si el trade excede la perdida diaria restante
            if day_pnl + pnl < -dll:
                pnl = -dll - day_pnl
                dll_stops += 1

            day_pnl += pnl
            bal += pnl
            if bal > peak:
                peak = bal

            if bal <= peak - max_loss:
                break
            if bal >= target:
                passes += 1
                trades_to_pass.append(t)
                break

    pass_rate = passes / sims
    return {
        "pass_pct": pass_rate * 100.0,
        "one_in": (1.0 / pass_rate) if pass_rate > 0 else float("inf"),
        "avg_trades": float(np.mean(trades_to_pass)) if trades_to_pass else float("inf"),
        "cost_per_funded": (fee / pass_rate) if pass_rate > 0 else float("inf"),
        "dll_rate": (dll_stops / sims) * 100.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", type=int, default=100)
    ap.add_argument("--dll", type=float, default=600.0)
    ap.add_argument("--sims", type=int, default=5000)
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
            tolerance=pd.Timedelta(minutes=15),
        )
        parts.append(merged)

    m = pd.concat(parts, ignore_index=True).dropna(subset=["close", "ema"])
    ema_r = m[m["close"] >= m["ema"]]["r"].to_numpy(dtype=float)

    print(f"=== LUCID 25K FLEX c/DLL ${args.dll:.0f} | EMA>={args.ema} (n={len(ema_r)}) ===")
    for risk in (100, 150, 200, 250):
        st = sim_25k_eval_dll(ema_r, float(risk), dll=args.dll, sims=args.sims)
        print(
            f"1R=${risk:3d} | Pass={st['pass_pct']:5.1f}% (1 en {st['one_in']:4.2f}) | "
            f"Trades={st['avg_trades']:4.1f} | Costo/Fondeada=${st['cost_per_funded']:6.2f} | "
            f"Cortes DLL/sim={st['dll_rate']:5.1f}%"
        )


if __name__ == "__main__":
    main()
