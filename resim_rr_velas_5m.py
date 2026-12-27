from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path.home() / "datos_backtest"
TRADES_CSV = DATA_DIR / "operaciones_backtest_turbo.csv"


def load_candles(sym: str, year: int) -> pd.DataFrame | None:
    p = DATA_DIR / f"{sym}_{year}_5m.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p, usecols=["Timestamp", "Open", "High", "Low", "Close", "Spread"])
    c["ts"] = pd.to_datetime(c["Timestamp"], errors="coerce", utc=True)
    c = c.dropna(subset=["ts", "Open", "High", "Low", "Close"]).sort_values("ts").reset_index(drop=True)
    c["ema100"] = c["Close"].ewm(span=100, adjust=False).mean()
    prev_close = c["Close"].shift(1)
    tr = pd.concat([
        c["High"] - c["Low"],
        (c["High"] - prev_close).abs(),
        (c["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    c["atr14"] = tr.rolling(14, min_periods=14).mean()
    return c


def simulate_trade(
    highs: np.ndarray,
    lows: np.ndarray,
    start_idx: int,
    entry_price: float,
    sl_dist: float,
    tp_r: float,
    direction: int,
    max_bars: int = 72,
) -> float:
    # direction: 1 = LONG, -1 = SHORT
    if direction == 1:
        sl_price = entry_price - sl_dist
        tp_price = entry_price + sl_dist * tp_r
        end_idx = min(start_idx + max_bars, len(highs))
        for i in range(start_idx + 1, end_idx):
            if lows[i] <= sl_price:
                return -1.0
            if highs[i] >= tp_price:
                return tp_r
    else:
        sl_price = entry_price + sl_dist
        tp_price = entry_price - sl_dist * tp_r
        end_idx = min(start_idx + max_bars, len(highs))
        for i in range(start_idx + 1, end_idx):
            if highs[i] >= sl_price:
                return -1.0
            if lows[i] <= tp_price:
                return tp_r
    return 0.0  # cierre por tiempo sin tocar SL ni TP


def main() -> None:
    df = pd.read_csv(TRADES_CSV)
    df = df[df["mod"] == "ATR_CVD"].copy()
    df["op_ts"] = pd.to_datetime(df["op"], errors="coerce", utc=True).dt.floor("5min")
    op_ny = df["op_ts"].dt.tz_convert("America/New_York")
    df = df[(op_ny.dt.hour >= 9) & (op_ny.dt.hour < 12)].dropna(subset=["op_ts", "year"])

    rr_targets = (2.0, 2.5, 3.0, 3.5, 4.0)
    results: dict[float, list[float]] = {rr: [] for rr in rr_targets}
    spread_haircut = 0.10

    for (sym, year), g in df.groupby(["sym", "year"]):
        c = load_candles(str(sym), int(year))
        if c is None:
            continue
        ts_to_idx = {ts: i for i, ts in enumerate(c["ts"])}
        highs = c["High"].to_numpy(dtype=float)
        lows = c["Low"].to_numpy(dtype=float)
        closes = c["Close"].to_numpy(dtype=float)
        emas = c["ema100"].to_numpy(dtype=float)
        atrs = c["atr14"].to_numpy(dtype=float)

        for op_ts in g["op_ts"]:
            idx = ts_to_idx.get(op_ts)
            if idx is None or np.isnan(atrs[idx]) or atrs[idx] <= 0:
                continue
            # Solo trades alineados con EMA 100 (filtro obligatorio)
            direction = 1 if closes[idx] >= emas[idx] else -1
            if direction != 1:
                continue
            entry = closes[idx]
            sl_dist = atrs[idx] * 1.5  # referencia estructural de 1R en 5m
            for rr in rr_targets:
                r = simulate_trade(highs, lows, idx, entry, sl_dist, rr, direction)
                results[rr].append(r - spread_haircut)

    print("=== RE-SIMULACION EN VELAS 5M | ATR_CVD + EMA>=100 (SL=1.5*ATR, Spread=0.10R) ===")
    print(f"{'TP':<8} {'Trades':>6} {'Win%':>6} {'SumR':>8} {'AvgR':>8} {'MaxDD':>8}")
    print("-" * 50)
    for rr in rr_targets:
        arr = np.array(results[rr], dtype=float)
        if len(arr) == 0:
            continue
        eq = np.cumsum(arr)
        dd = (eq - np.maximum.accumulate(eq)).min()
        wr = (arr > 0).mean() * 100.0
        print(f"{rr:.1f}R    {len(arr):>6d} {wr:>5.1f}% {arr.sum():>+8.2f} {arr.mean():>+8.3f} {dd:>+8.2f}R")


if __name__ == "__main__":
    main()
