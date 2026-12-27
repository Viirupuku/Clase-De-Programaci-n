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


def sim_25k_eval(r_arr: np.ndarray, risk_usd: float, sims: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    target = 1250.0
    max_loss = -1000.0
    fee = 54.20
    n = len(r_arr)

    passes = 0
    trades_to_pass = []
    # Para simular EOD y limite diario simple agrupamos en bloques de ~1 trade/dia (conservador)
    # Si el trade individual excede +$500, la consistencia del 40% solo obliga a sumar mas profit,
    # por lo que aqui evaluamos si llega a +1250 antes de tocar -1000 (capping por trade a +500 como cota conservadora).
    capped_r = np.minimum(r_arr * risk_usd, 500.0)
    raw_usd = r_arr * risk_usd

    for _ in range(sims):
        bal = 0.0
        peak = 0.0
        t = 0
        # draw blocks
        idxs = rng.integers(0, n, size=400)
        for idx in idxs:
            t += 1
            pnl = capped_r[idx] if raw_usd[idx] > 500.0 else raw_usd[idx]
            bal += pnl
            if bal > peak:
                peak = bal
            if bal <= peak - abs(max_loss):
                break
            if bal >= target:
                passes += 1
                trades_to_pass.append(t)
                break

    pass_rate = passes / sims
    cost_per_funded = fee / pass_rate if pass_rate > 0 else float("inf")
    avg_trades = float(np.mean(trades_to_pass)) if trades_to_pass else float("inf")
    return {
        "pass_pct": pass_rate * 100.0,
        "one_in": (1.0 / pass_rate) if pass_rate > 0 else float("inf"),
        "avg_trades": avg_trades,
        "cost_per_funded": cost_per_funded,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", type=int, default=100)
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
    base_r = m["r"].to_numpy(dtype=float)
    ema_r = m[m["close"] >= m["ema"]]["r"].to_numpy(dtype=float)

    print("=== SIMULACION TURBO: LUCID 25K FLEX (Meta +$1,250 | MaxDD -$1,000 | Fee $54.20) ===")
    for label, arr in [("BASE 09-12", base_r), (f"EMA>={args.ema}", ema_r)]:
        print(f"\n--- {label} (n={len(arr)}) ---")
        for risk in (100, 150, 200, 250, 333):
            st = sim_25k_eval(arr, float(risk), sims=args.sims)
            print(
                f"1R=${risk:3d} | Pass={st['pass_pct']:5.1f}% (1 de cada {st['one_in']:4.2f}) | "
                f"Trades={st['avg_trades']:4.1f} | Costo/Fondeada=${st['cost_per_funded']:6.2f}"
            )


if __name__ == "__main__":
    main()
