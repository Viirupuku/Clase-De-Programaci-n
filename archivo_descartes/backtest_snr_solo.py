import glob
import numpy as np
import pandas as pd

TZ_NY = "America/New_York"
ASSETS = {
    "US30":   {"glob": "/data/data/com.termux/files/home/datos_backtest/US30_*_5m.csv",   "spread": 2.0,  "tp_r": 2.0},
    "USTECH": {"glob": "/data/data/com.termux/files/home/datos_backtest/USTEC*_5m.csv", "spread": 1.5,  "tp_r": 2.0},
    "US500":  {"glob": "/data/data/com.termux/files/home/datos_backtest/US500_*_5m.csv",  "spread": 0.8,  "tp_r": 2.0},
    "XAUUSD": {"glob": "/data/data/com.termux/files/home/datos_backtest/XAUUSD_*_5m.csv", "spread": 0.35, "tp_r": 2.0},
}

def load_symbol(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f)
        col = "Timestamp" if "Timestamp" in df.columns else df.columns[0]
        ts = pd.to_datetime(df[col], utc=True, errors="coerce")
        df = df.assign(ts=ts).dropna(subset=["ts"]).set_index("ts").sort_index()
        df.index = df.index.tz_convert(TZ_NY)
        frames.append(df[["Open", "High", "Low", "Close"]])
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="first")]

def eval_snr(df, spread_pts, tp_r, win=24, max_trades_day=2):
    # Nivel estructural previo (sin mirar adelante)
    lvl_high = df["High"].shift(1).rolling(win).max()
    lvl_low = df["Low"].shift(1).rolling(win).min()

    idx = df.index
    opens, highs, lows, closes = (
        df["Open"].to_numpy(),
        df["High"].to_numpy(),
        df["Low"].to_numpy(),
        df["Close"].to_numpy(),
    )
    lh, ll = lvl_high.to_numpy(), lvl_low.to_numpy()

    # Estado de flip activo: RBS (soporte tras romper resistencia) o SBR (resistencia tras romper soporte)
    active_level = np.nan
    active_side = None  # "LONG" (RBS) o "SHORT" (SBR)
    break_idx = -10**9

    trades = []
    current_day = None
    day_trades = 0
    in_trade_until = -1

    for i in range(win + 2, len(df) - 1):
        t = idx[i]
        if t.date() != current_day:
            current_day = t.date()
            day_trades = 0

        # Detectar ruptura con cierre (flip)
        if not np.isnan(lh[i - 1]) and closes[i] > lh[i - 1] and closes[i] > opens[i]:
            active_level = lh[i - 1]
            active_side = "LONG"   # RBS
            break_idx = i
        elif not np.isnan(ll[i - 1]) and closes[i] < ll[i - 1] and closes[i] < opens[i]:
            active_level = ll[i - 1]
            active_side = "SHORT"  # SBR
            break_idx = i

        if active_side is None or (i - break_idx) > 48:
            continue
        if t.hour < 7 or t.hour >= 12 or i <= in_trade_until or day_trades >= max_trades_day:
            continue

        # Retesteo del nivel flip con rechazo en la misma vela
        retest = False
        if active_side == "LONG":
            retest = (lows[i] <= active_level) and (closes[i] > active_level) and (closes[i] > opens[i])
        else:
            retest = (highs[i] >= active_level) and (closes[i] < active_level) and (closes[i] < opens[i])

        if not retest:
            continue

        if active_side == "LONG":
            entry = closes[i] + spread_pts * 0.5
            sl = min(lows[i], active_level) - spread_pts * 0.5
            risk = entry - sl
            tp = entry + tp_r * risk
        else:
            entry = closes[i] - spread_pts * 0.5
            sl = max(highs[i], active_level) + spread_pts * 0.5
            risk = sl - entry
            tp = entry - tp_r * risk

        if risk <= 0:
            continue

        outcome_r = None
        exit_i = min(i + 72, len(df) - 1)
        for j in range(i + 1, exit_i + 1):
            if active_side == "LONG":
                if lows[j] <= sl:
                    outcome_r, exit_i = -1.0, j
                    break
                if highs[j] >= tp:
                    outcome_r, exit_i = tp_r, j
                    break
            else:
                if highs[j] >= sl:
                    outcome_r, exit_i = -1.0, j
                    break
                if lows[j] <= tp:
                    outcome_r, exit_i = tp_r, j
                    break

        if outcome_r is None:
            raw_move = (closes[exit_i] - entry) if active_side == "LONG" else (entry - closes[exit_i])
            outcome_r = raw_move / risk

        trades.append(outcome_r)
        day_trades += 1
        in_trade_until = exit_i
        active_side = None  # consume el retesteo para no encadenar duplicados

    if not trades:
        return None
    s = pd.Series(trades)
    cum = s.cumsum()
    return {
        "trades": len(s),
        "win_pct": (s > 0).mean() * 100,
        "exp_r": s.mean(),
        "total_r": cum.iloc[-1],
        "max_dd": (cum - cum.cummax()).min(),
    }

if __name__ == "__main__":
    for sym, cfg in ASSETS.items():
        df = load_symbol(cfg["glob"])
        if df is None:
            print(f"{sym}: sin CSV en ~/datos_backtest")
            continue
        r = eval_snr(df, cfg["spread"], cfg["tp_r"])
        if r is None:
            print(f"{sym}: sin trades")
            continue
        print(
            f"{sym} [SNR]: Trades={r['trades']} | Win%={r['win_pct']:.2f}% | "
            f"Exp={r['exp_r']:.3f}R | Total={r['total_r']:.2f}R | MaxDD={r['max_dd']:.2f}R"
        )
