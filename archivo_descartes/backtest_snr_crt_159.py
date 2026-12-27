import glob
import pandas as pd
import numpy as np

DATA_GLOB = "/data/data/com.termux/files/home/datos_backtest/US30_*_5m.csv"
TZ_NY = "America/New_York"
SPREAD_PTS = 2.0      # Ajusta al spread/comisión realista en puntos de US30
TP_R = 2.0
MAX_TRADES_DAY = 2

def load_us30():
    files = sorted(glob.glob(DATA_GLOB))
    if not files:
        raise FileNotFoundError(f"No se encontraron CSV en {DATA_GLOB}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        ts = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
        df = df.assign(ts=ts).dropna(subset=["ts"]).set_index("ts").sort_index()
        df.index = df.index.tz_convert(TZ_NY)
        frames.append(df[["Open", "High", "Low", "Close"]])
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="first")]

def run_backtest(df):
    # Ventana CRT simple en 5m: rango previo de N velas (ej. 12 = 1h) para detectar barrido y reversión
    lookback = 12
    prev_high = df["High"].shift(1).rolling(lookback).max()
    prev_low = df["Low"].shift(1).rolling(lookback).min()

    # Barrido bajista (sweep de mínimo previo con cierre recuperando dentro del rango)
    sweep_low = (df["Low"] < prev_low) & (df["Close"] > prev_low) & (df["Close"] > df["Open"])
    # Barrido alcista (sweep de máximo previo con cierre devolviéndose dentro del rango)
    sweep_high = (df["High"] > prev_high) & (df["Close"] < prev_high) & (df["Close"] < df["Open"])

    trades = []
    current_day = None
    day_trades = 0
    in_trade_until = None

    idx = df.index
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    sweeps_l = sweep_low.fillna(False).to_numpy()
    sweeps_h = sweep_high.fillna(False).to_numpy()
    ref_lows = prev_low.to_numpy()
    ref_highs = prev_high.to_numpy()

    for i in range(lookback + 1, len(df) - 1):
        t = idx[i]
        if t.hour < 7 or t.hour >= 12:
            continue
        day = t.date()
        if day != current_day:
            current_day = day
            day_trades = 0
        if day_trades >= MAX_TRADES_DAY:
            continue
        if in_trade_until is not None and i <= in_trade_until:
            continue

        side = None
        if sweeps_l[i] and not np.isnan(ref_lows[i]):
            side = "LONG"
            entry = closes[i] + SPREAD_PTS * 0.5
            sl = lows[i] - SPREAD_PTS * 0.5
            risk = entry - sl
            tp = entry + TP_R * risk
        elif sweeps_h[i] and not np.isnan(ref_highs[i]):
            side = "SHORT"
            entry = closes[i] - SPREAD_PTS * 0.5
            sl = highs[i] + SPREAD_PTS * 0.5
            risk = sl - entry
            tp = entry - TP_R * risk

        if side is None or risk <= 0:
            continue

        outcome_r = None
        exit_i = min(i + 72, len(df) - 1)  # Límite de 6h en 5m
        for j in range(i + 1, exit_i + 1):
            if side == "LONG":
                if lows[j] <= sl:
                    outcome_r = -1.0
                    exit_i = j
                    break
                if highs[j] >= tp:
                    outcome_r = TP_R
                    exit_i = j
                    break
            else:
                if highs[j] >= sl:
                    outcome_r = -1.0
                    exit_i = j
                    break
                if lows[j] <= tp:
                    outcome_r = TP_R
                    exit_i = j
                    break

        if outcome_r is None:
            raw_move = (closes[exit_i] - entry) if side == "LONG" else (entry - closes[exit_i])
            outcome_r = raw_move / risk

        trades.append((t, side, outcome_r))
        day_trades += 1
        in_trade_until = exit_i

    res = pd.DataFrame(trades, columns=["time", "side", "r"])
    if res.empty:
        print("Sin trades.")
        return
    win_rate = (res["r"] > 0).mean() * 100
    expectancy = res["r"].mean()
    cum_r = res["r"].cumsum()
    max_dd = (cum_r - cum_r.cummax()).min()
    print(f"Trades: {len(res)} | Win%: {win_rate:.2f}% | Exp: {expectancy:.3f}R | Total: {cum_r.iloc[-1]:.2f}R | MaxDD: {max_dd:.2f}R")

if __name__ == "__main__":
    df = load_us30()
    run_backtest(df)
