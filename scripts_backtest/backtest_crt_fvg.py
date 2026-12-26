import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class Config:
    symbol: str = "NQ=F"
    csv_path: str | None = None
    period: str = "60d"
    interval: str = "15m"
    tz_ny: str = "America/New_York"
    rr_cap: float = 2.5
    tp_mode: str = "cap"        # "cap" (fija en rr_cap) o "crt" (extremo 4H acotado)
    be_at: float | None = 1.0     # mover SL a break-even al tocar este R
    session_start_h: int = 8
    session_end_h: int = 15
    require_fvg: bool = True
    fvg_lookback: int = 6
    max_hold_bars: int = 96


def load_ohlc(cfg: Config) -> pd.DataFrame:
    if cfg.csv_path:
        df = pd.read_csv(cfg.csv_path)
        dt_col = next((c for c in ["datetime", "date", "time", "timestamp"] if c in df.columns), df.columns[0])
        df[dt_col] = pd.to_datetime(df[dt_col], utc=True, errors="coerce")
        df = df.dropna(subset=[dt_col]).set_index(dt_col).sort_index()
        df = df.rename(columns={c: c.lower() for c in df.columns})
        req = ["open", "high", "low", "close"]
        missing = [c for c in req if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas en CSV: {missing}")
        df = df[req].astype(float)
    else:
        import yfinance as yf
        df = yf.download(cfg.symbol, period=cfg.period, interval=cfg.interval, auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna().astype(float)

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tz_convert(cfg.tz_ny)


def build_4h_crt_map(df_intra: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    df_utc = df_intra.tz_convert("UTC")
    h4 = df_utc.resample("4h").agg(high=("high", "max"), low=("low", "min")).dropna(how="all")
    h4["crt_high"] = h4["high"].shift(1)
    h4["crt_low"] = h4["low"].shift(1)
    block_utc = df_utc.index.floor("4h")
    return h4["crt_high"].reindex(block_utc).to_numpy(), h4["crt_low"].reindex(block_utc).to_numpy()


def find_recent_fvg(df: pd.DataFrame, idx: int, side: str, lookback: int) -> tuple[bool, float, float]:
    start = max(2, idx - lookback)
    for j in range(idx, start - 1, -1):
        if side == "long":
            low_curr, high_prev2 = df["low"].iloc[j], df["high"].iloc[j - 2]
            if low_curr > high_prev2:
                return True, high_prev2, low_curr
        else:
            high_curr, low_prev2 = df["high"].iloc[j], df["low"].iloc[j - 2]
            if high_curr < low_prev2:
                return True, high_curr, low_prev2
    return False, np.nan, np.nan


def evaluate_trade(
    df: pd.DataFrame,
    start_idx: int,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    rr_target: float,
    be_at: float | None,
    max_bars: int,
) -> float:
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0
    be_trigger = entry + be_at * risk if (be_at is not None and side == "long") else (
        entry - be_at * risk if be_at is not None else None
    )
    active_sl = sl
    be_armed = False

    window = df.iloc[start_idx : min(start_idx + max_bars, len(df))]
    for _, r in window.iterrows():
        if side == "long":
            if r["low"] <= active_sl:
                return 0.0 if be_armed else -1.0
            if be_trigger is not None and not be_armed and r["high"] >= be_trigger:
                active_sl = entry
                be_armed = True
            if r["high"] >= tp:
                return rr_target
        else:
            if r["high"] >= active_sl:
                return 0.0 if be_armed else -1.0
            if be_trigger is not None and not be_armed and r["low"] <= be_trigger:
                active_sl = entry
                be_armed = True
            if r["low"] <= tp:
                return rr_target

    last_close = window["close"].iloc[-1]
    pnl = (last_close - entry) / risk if side == "long" else (entry - last_close) / risk
    floor_r = 0.0 if be_armed else -1.0
    return float(np.clip(pnl, floor_r, rr_target))


def simulate_crt_fvg(df_intra: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    crt_high, crt_low = build_4h_crt_map(df_intra)
    trades = []
    n = len(df_intra)
    i = 3
    while i < n - 2:
        ts = df_intra.index[i]
        if not (cfg.session_start_h <= ts.hour < cfg.session_end_h):
            i += 1
            continue
        ch, cl = crt_high[i], crt_low[i]
        if np.isnan(ch) or np.isnan(cl) or ch <= cl:
            i += 1
            continue

        row = df_intra.iloc[i]

        swept_low = (row["low"] < cl) and (row["close"] > cl)
        fvg_ok, fvg_low, fvg_high = find_recent_fvg(df_intra, i, "long", cfg.fvg_lookback)
        if swept_low and (not cfg.require_fvg or fvg_ok):
            entry = (fvg_low + fvg_high) / 2.0 if fvg_ok else row["close"]
            sl = row["low"]
            risk = entry - sl
            if risk > 0 and ch > entry:
                rr_crt = (ch - entry) / risk
                rr_target = cfg.rr_cap if cfg.tp_mode == "cap" else min(rr_crt, cfg.rr_cap)
                tp = entry + rr_target * risk
                r_out = evaluate_trade(df_intra, i + 1, "long", entry, sl, tp, rr_target, cfg.be_at, cfg.max_hold_bars)
                trades.append({"time": ts, "side": "long", "r": r_out})
                i += 4
                continue

        swept_high = (row["high"] > ch) and (row["close"] < ch)
        fvg_ok, fvg_low, fvg_high = find_recent_fvg(df_intra, i, "short", cfg.fvg_lookback)
        if swept_high and (not cfg.require_fvg or fvg_ok):
            entry = (fvg_low + fvg_high) / 2.0 if fvg_ok else row["close"]
            sl = row["high"]
            risk = sl - entry
            if risk > 0 and entry > cl:
                rr_crt = (entry - cl) / risk
                rr_target = cfg.rr_cap if cfg.tp_mode == "cap" else min(rr_crt, cfg.rr_cap)
                tp = entry - rr_target * risk
                r_out = evaluate_trade(df_intra, i + 1, "short", entry, sl, tp, rr_target, cfg.be_at, cfg.max_hold_bars)
                trades.append({"time": ts, "side": "short", "r": r_out})
                i += 4
                continue

        i += 1
    return pd.DataFrame(trades)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NQ=F")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--period", default="60d")
    ap.add_argument("--interval", default="15m")
    ap.add_argument("--rr-cap", type=float, default=2.5)
    ap.add_argument("--tp-mode", choices=["cap", "crt"], default="cap")
    ap.add_argument("--be-at", type=float, default=1.0)
    ap.add_argument("--no-be", action="store_true")
    ap.add_argument("--session-start", type=int, default=8)
    ap.add_argument("--session-end", type=int, default=15)
    ap.add_argument("--fvg-lookback", type=int, default=6)
    ap.add_argument("--no-fvg", action="store_true")
    args = ap.parse_args()

    cfg = Config(
        symbol=args.symbol,
        csv_path=args.csv,
        period=args.period,
        interval=args.interval,
        rr_cap=args.rr_cap,
        tp_mode=args.tp_mode,
        be_at=None if args.no_be else args.be_at,
        session_start_h=args.session_start,
        session_end_h=args.session_end,
        require_fvg=not args.no_fvg,
        fvg_lookback=args.fvg_lookback,
    )

    df_intra = load_ohlc(cfg)
    trades = simulate_crt_fvg(df_intra, cfg)
    print(f"{cfg.symbol} | mode={cfg.tp_mode} | rr={cfg.rr_cap} | be={cfg.be_at} | n={len(trades)}")
    if not trades.empty:
        eq = trades["r"].cumsum()
        dd = (eq - eq.cummax()).min()
        wr = (trades["r"] > 0).mean() * 100
        print(f"R={trades['r'].sum():.2f}R | avg={trades['r'].mean():.3f}R | WR={wr:.2f}% | MaxDD={dd:.2f}R")


if __name__ == "__main__":
    main()
