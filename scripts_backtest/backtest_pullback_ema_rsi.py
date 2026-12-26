import numpy as np
import pandas as pd
import yfinance as yf
from datetime import time

SYMBOL = "EURUSD=X"
PERIOD = "60d"
INITIAL_BALANCE = 50.0
RISK_PCT = 0.015
RR_RATIO = 2.0
MAX_TRADES_PER_DAY = 3
MAX_LOSSES_PER_DAY = 2
SPREAD_POINTS = 0.00008
COMMISSION_PER_TRADE_PCT = 0.0001
NY_START = time(8, 30)
NY_END = time(11, 30)

def load_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(symbol, period=period, interval=interval, progress=False)
    if df.empty:
        raise ValueError(f"No se pudieron descargar datos para {symbol}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].copy().dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df.index = df.index.tz_convert("America/New_York")
    return df

def add_indicators(df: pd.DataFrame, htf: str = "15min") -> pd.DataFrame:
    df = df.copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    df_htf = df["Close"].resample(htf).last().dropna()
    ema200_htf = df_htf.ewm(span=200, adjust=False).mean().shift(1)
    df["HTF_EMA200"] = ema200_htf.reindex(df.index, method="ffill")
    return df.dropna()

def run_backtest(df: pd.DataFrame, use_be: bool):
    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_dd = 0.0
    trades = []

    in_trade = False
    direction = None
    entry_price = sl = tp = risk_dist = risk_usd = 0.0
    be_active = False
    current_day = None
    daily_trades = daily_losses = 0

    for i in range(5, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        ts = df.index[i]
        day = ts.date()

        if day != current_day:
            current_day = day
            daily_trades = daily_losses = 0

        if in_trade:
            exit_price = result = None
            if direction == "LONG":
                if use_be and not be_active and row["High"] >= entry_price + risk_dist:
                    sl = entry_price + SPREAD_POINTS
                    be_active = True
                if row["Low"] <= sl:
                    exit_price = sl
                    result = "BE" if be_active else "LOSS"
                elif row["High"] >= tp:
                    exit_price = tp
                    result = "WIN"
                if exit_price is not None:
                    pnl_gross = ((exit_price - entry_price) / risk_dist) * risk_usd
            else:
                if use_be and not be_active and row["Low"] <= entry_price - risk_dist:
                    sl = entry_price - SPREAD_POINTS
                    be_active = True
                if row["High"] >= sl:
                    exit_price = sl
                    result = "BE" if be_active else "LOSS"
                elif row["Low"] <= tp:
                    exit_price = tp
                    result = "WIN"
                if exit_price is not None:
                    pnl_gross = ((entry_price - exit_price) / risk_dist) * risk_usd

            if exit_price is not None:
                spread_cost = (SPREAD_POINTS / risk_dist) * risk_usd
                comm_cost = risk_usd * (COMMISSION_PER_TRADE_PCT * 100) * 0.05
                pnl_net = pnl_gross - spread_cost - comm_cost
                balance += pnl_net
                peak_balance = max(peak_balance, balance)
                max_dd = max(max_dd, ((peak_balance - balance) / peak_balance) * 100)
                if result == "LOSS":
                    daily_losses += 1
                trades.append({"result": result, "pnl_net": pnl_net, "spread": spread_cost})
                in_trade = be_active = False
            continue

        if not (NY_START <= ts.time() <= NY_END):
            continue
        if daily_trades >= MAX_TRADES_PER_DAY or daily_losses >= MAX_LOSSES_PER_DAY or balance <= 1.0:
            continue

        recent = df.iloc[i - 3:i]
        uptrend = (
            row["Close"] > row["HTF_EMA200"]
            and row["Close"] > row["EMA200"]
            and row["EMA20"] > row["EMA50"]
            and row["EMA20"] > prev["EMA20"]
        )
        pullback_long = (
            (recent["Low"] <= recent["EMA20"]).any()
            and (recent["Close"] >= recent["EMA50"]).all()
            and recent["RSI14"].min() > 45
        )
        trigger_long = row["Close"] > row["Open"] and row["Close"] > row["EMA20"]

        downtrend = (
            row["Close"] < row["HTF_EMA200"]
            and row["Close"] < row["EMA200"]
            and row["EMA20"] < row["EMA50"]
            and row["EMA20"] < prev["EMA20"]
        )
        pullback_short = (
            (recent["High"] >= recent["EMA20"]).any()
            and (recent["Close"] <= recent["EMA50"]).all()
            and recent["RSI14"].max() < 55
        )
        trigger_short = row["Close"] < row["Open"] and row["Close"] < row["EMA20"]

        if uptrend and pullback_long and trigger_long:
            dist = row["Close"] - (recent["Low"].min() - SPREAD_POINTS)
            if dist > SPREAD_POINTS * 5:
                direction, entry_price, risk_dist = "LONG", row["Close"], dist
                sl, tp = entry_price - dist, entry_price + dist * RR_RATIO
                risk_usd, in_trade, daily_trades = balance * RISK_PCT, True, daily_trades + 1
        elif downtrend and pullback_short and trigger_short:
            dist = (recent["High"].max() + SPREAD_POINTS) - row["Close"]
            if dist > SPREAD_POINTS * 5:
                direction, entry_price, risk_dist = "SHORT", row["Close"], dist
                sl, tp = entry_price + dist, entry_price - dist * RR_RATIO
                risk_usd, in_trade, daily_trades = balance * RISK_PCT, True, daily_trades + 1

    return pd.DataFrame(trades), balance, max_dd

def summary(label, tdf, bal, dd):
    if tdf.empty:
        print(f"{label}: Sin trades")
        return
    w = (tdf["result"] == "WIN").sum()
    b = (tdf["result"] == "BE").sum()
    l = (tdf["result"] == "LOSS").sum()
    gp = tdf.loc[tdf["pnl_net"] > 0, "pnl_net"].sum()
    gl = abs(tdf.loc[tdf["pnl_net"] < 0, "pnl_net"].sum())
    pf = gp / gl if gl > 0 else float("inf")
    wr = w / (w + l) * 100 if (w + l) > 0 else 0
    print(f"{label}")
    print(f"  Bal: ${bal:.2f} | W:{w} BE:{b} L:{l} | WR(sin BE): {wr:.1f}% | PF: {pf:.2f} | DD: {dd:.1f}% | Sprd: ${tdf['spread'].sum():.2f}")

if __name__ == "__main__":
    print(f"\n=== COMPARATIVA {SYMBOL} ({PERIOD}) ===")
    for interval, htf in [("5m", "15min"), ("15m", "1h")]:
        df = add_indicators(load_data(SYMBOL, PERIOD, interval), htf=htf)
        for use_be in [True, False]:
            be_txt = "Con BE (+1R)" if use_be else "Sin BE"
            tdf, bal, dd = run_backtest(df, use_be=use_be)
            summary(f"[{interval}] {be_txt}", tdf, bal, dd)
