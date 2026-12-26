import numpy as np
import pandas as pd
import yfinance as yf
from datetime import time

# (etiqueta_exness, ticker_yfinance, spread_estimado_en_precio)
# Ajusta el spread al valor real promedio que veas en tu MT4/MT5 de Exness
ASSETS = [
    ("EURUSDc", "EURUSD=X", 0.00012),  # ~1.2 pips estimados
    ("GBPUSDc", "GBPUSD=X", 0.00015),  # ~1.5 pips estimados
    ("XAUUSDc", "GC=F",     0.30),     # ~$0.30 estimados
]

PERIOD = "60d"
INTERVAL = "5m"

INITIAL_BALANCE_USD = 50.0
INITIAL_BALANCE_USC = INITIAL_BALANCE_USD * 100.0  # 5,000 USC
RISK_PCT = 0.015           # 1.5% por operación (75 USC al inicio)
COMMISSION_PER_TRADE = 0.0 # Standard Cent: sin comisión adicional
MAX_TRADES_PER_DAY = 3
MAX_LOSSES_PER_DAY = 2

NY_START = time(8, 30)
NY_END = time(12, 0)

def load_data(symbol: str) -> pd.DataFrame:
    df = yf.download(symbol, period=PERIOD, interval=INTERVAL, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].copy().dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df.index = df.index.tz_convert("America/New_York")
    return df

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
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

    df_htf = df["Close"].resample("15min").last().dropna()
    df["HTF_EMA200"] = df_htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
    return df.dropna()

def run_bt(df: pd.DataFrame, spread: float, rr: float):
    bal = peak = INITIAL_BALANCE_USC
    max_dd = 0.0
    trades = []
    in_trade = be_active = False
    direction = None
    entry = sl = tp = dist = risk_usc = 0.0
    cur_day = None
    d_trades = d_losses = 0

    for i in range(5, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        ts = df.index[i]
        if ts.date() != cur_day:
            cur_day = ts.date()
            d_trades = d_losses = 0

        if in_trade:
            exit_p = res = None
            if direction == "LONG":
                if not be_active and row["High"] >= entry + dist:
                    sl, be_active = entry + spread, True
                if row["Low"] <= sl:
                    exit_p, res = sl, ("BE" if be_active else "LOSS")
                elif row["High"] >= tp:
                    exit_p, res = tp, "WIN"
                if exit_p is not None:
                    gross = ((exit_p - entry) / dist) * risk_usc
            else:
                if not be_active and row["Low"] <= entry - dist:
                    sl, be_active = entry - spread, True
                if row["High"] >= sl:
                    exit_p, res = sl, ("BE" if be_active else "LOSS")
                elif row["Low"] <= tp:
                    exit_p, res = tp, "WIN"
                if exit_p is not None:
                    gross = ((entry - exit_p) / dist) * risk_usc

            if exit_p is not None:
                sprd_cost = (spread / dist) * risk_usc
                net = gross - sprd_cost - COMMISSION_PER_TRADE
                bal += net
                peak = max(peak, bal)
                max_dd = max(max_dd, (peak - bal) / peak * 100)
                if res == "LOSS":
                    d_losses += 1
                trades.append((res, net, sprd_cost))
                in_trade = be_active = False
            continue

        if not (NY_START <= ts.time() <= NY_END) or d_trades >= MAX_TRADES_PER_DAY or d_losses >= MAX_LOSSES_PER_DAY or bal <= 100:
            continue

        rec = df.iloc[i - 3:i]
        up = row["Close"] > row["HTF_EMA200"] and row["Close"] > row["EMA200"] and row["EMA20"] > row["EMA50"] and row["EMA20"] > prev["EMA20"]
        pb_up = (rec["Low"] <= rec["EMA20"]).any() and (rec["Close"] >= rec["EMA50"]).all() and rec["RSI14"].min() > 45
        tr_up = row["Close"] > row["Open"] and row["Close"] > row["EMA20"]

        dn = row["Close"] < row["HTF_EMA200"] and row["Close"] < row["EMA200"] and row["EMA20"] < row["EMA50"] and row["EMA20"] < prev["EMA20"]
        pb_dn = (rec["High"] >= rec["EMA20"]).any() and (rec["Close"] <= rec["EMA50"]).all() and rec["RSI14"].max() < 55
        tr_dn = row["Close"] < row["Open"] and row["Close"] < row["EMA20"]

        # Filtro mínimo de distancia SL >= 6x spread para que el costo no ahogue el trade
        if up and pb_up and tr_up:
            d = row["Close"] - (rec["Low"].min() - spread)
            if d > spread * 6:
                direction, entry, dist = "LONG", row["Close"], d
                sl, tp, risk_usc = entry - d, entry + d * rr, bal * RISK_PCT
                in_trade, d_trades = True, d_trades + 1
        elif dn and pb_dn and tr_dn:
            d = (rec["High"].max() + spread) - row["Close"]
            if d > spread * 6:
                direction, entry, dist = "SHORT", row["Close"], d
                sl, tp, risk_usc = entry + d, entry - d * rr, bal * RISK_PCT
                in_trade, d_trades = True, d_trades + 1

    if not trades:
        return None
    tdf = pd.DataFrame(trades, columns=["res", "net", "sprd"])
    w = (tdf["res"] == "WIN").sum()
    b = (tdf["res"] == "BE").sum()
    l = (tdf["res"] == "LOSS").sum()
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else float("inf")
    return bal, w, b, l, pf, max_dd, tdf["sprd"].sum()

print(f"\n=== EXNESS STANDARD CENT | 5,000 USC ($50 USD) | 5m + BE(+1R) ===")
for name, sym, sprd in ASSETS:
    raw = load_data(sym)
    if raw.empty:
        print(f"{name}: sin datos")
        continue
    df = add_indicators(raw)
    for rr in [1.5, 2.0]:
        out = run_bt(df, sprd, rr)
        if out is None:
            print(f"{name:8s} RR {rr}: Sin trades")
        else:
            bal, w, b, l, pf, dd, sp = out
            print(f"{name:8s} RR {rr} | {bal:7.1f} USC (${bal/100:5.2f}) | W:{w:2d} BE:{b:2d} L:{l:2d} | PF:{pf:.2f} | DD:{dd:4.1f}% | Sprd:${sp/100:.2f}")
