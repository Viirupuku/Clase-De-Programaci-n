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


def session_ny(hour: int) -> str:
    if 0 <= hour < 7:
        return "Asia/Madrug"
    if 7 <= hour < 9:
        return "Londres_Pre"
    if 9 <= hour < 12:
        return "NY_AM"
    if 12 <= hour < 17:
        return "NY_PM"
    return "Cierre_24h"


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
    end_idx = min(start_idx + max_bars, len(highs))
    if direction == 1:
        sl_price = entry_price - sl_dist
        tp_price = entry_price + sl_dist * tp_r
        for i in range(start_idx + 1, end_idx):
            if lows[i] <= sl_price:
                return -1.0
            if highs[i] >= tp_price:
                return tp_r
    else:
        sl_price = entry_price + sl_dist
        tp_price = entry_price - sl_dist * tp_r
        for i in range(start_idx + 1, end_idx):
            if highs[i] >= sl_price:
                return -1.0
            if lows[i] <= tp_price:
                return tp_r
    return 0.0


def run_scope(df: pd.DataFrame, label: str, spread_haircut: float = 0.10) -> None:
    rr_targets = (2.0, 2.5, 3.0, 3.5, 4.0)
    by_sess: dict[str, dict[float, list[float]]] = {}
    all_res: dict[float, list[float]] = {rr: [] for rr in rr_targets}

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

        for op_ts, sess in zip(g["op_ts"], g["sess"]):
            idx = ts_to_idx.get(op_ts)
            if idx is None or np.isnan(atrs[idx]) or atrs[idx] <= 0 or np.isnan(emas[idx]):
                continue
            direction = 1 if closes[idx] >= emas[idx] else -1
            entry = closes[idx]
            sl_dist = atrs[idx] * 1.5
            bucket = by_sess.setdefault(sess, {rr: [] for rr in rr_targets})
            for rr in rr_targets:
                r = simulate_trade(highs, lows, idx, entry, sl_dist, rr, direction) - spread_haircut
                bucket[rr].append(r)
                all_res[rr].append(r)

    print(f"\n================ {label} (Spread={spread_haircut:.2f}R) ================")
    for sess, buckets in sorted(by_sess.items()):
        print(f"--- Sesion: {sess} ---")
        for rr in rr_targets:
            arr = np.array(buckets[rr], dtype=float)
            if len(arr) == 0:
                continue
            eq = np.cumsum(arr)
            dd = (eq - np.maximum.accumulate(eq)).min()
            print(
                f"  TP {rr:.1f}R | n={len(arr):4d} | WR={(arr>0).mean()*100:4.1f}% | "
                f"SumR={arr.sum():+7.2f} | AvgR={arr.mean():+.3f} | DD={dd:+7.2f}R"
            )

    print("--- TOTAL ---")
    for rr in rr_targets:
        arr = np.array(all_res[rr], dtype=float)
        if len(arr) == 0:
            continue
        eq = np.cumsum(arr)
        dd = (eq - np.maximum.accumulate(eq)).min()
        print(
            f"  TP {rr:.1f}R | n={len(arr):4d} | WR={(arr>0).mean()*100:4.1f}% | "
            f"SumR={arr.sum():+7.2f} | AvgR={arr.mean():+.3f} | DD={dd:+7.2f}R"
        )


def main() -> None:
    df = pd.read_csv(TRADES_CSV)
    df = df[df["mod"] == "ATR_CVD"].copy()
    df["op_ts"] = pd.to_datetime(df["op"], errors="coerce", utc=True).dt.floor("5min")
    df = df.dropna(subset=["op_ts", "year"])
    op_ny = df["op_ts"].dt.tz_convert("America/New_York")
    df["sess"] = op_ny.dt.hour.map(session_ny)

    # 1) Solo XAUUSD en todas las sesiones
    run_scope(df[df["sym"] == "XAUUSD"], "XAUUSD TODAS LAS SESIONES")
    # 2) Todos los simbolos del CSV en todas las sesiones (referencia)
    run_scope(df, "TODOS LOS SIMBOLOS (XAUUSD+USTEC) TODAS LAS SESIONES")


if __name__ == "__main__":
    main()
