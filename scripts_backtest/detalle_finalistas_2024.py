import os
from datetime import time
import numpy as np
import pandas as pd

IN_CSV = os.path.expanduser("~/proyectos/US30_2024_5m.csv")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD_NY = 4.0
MAX_TRADES_PER_DAY = 3
MAX_LOSSES_PER_DAY = 2
NY_START, NY_END = time(10, 0), time(13, 0)

CONFIGS = [
    ("SinBE | RR 2.5 | MinSL 75", None, 2.5, 75.0),
    ("+1.0R | RR 2.5 | MinSL 55", 1.0,  2.5, 55.0),
    ("+1.0R | RR 3.0 | MinSL 75", 1.0,  3.0, 75.0),
]

df = pd.read_csv(IN_CSV, index_col="Timestamp", parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")

df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

d = df["Close"].diff()
ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

htf = df["Close"].resample("15min").last().dropna()
df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
df = df.dropna()


def run_detail(label, be_r, rr, min_sl):
    bal = peak = INITIAL_USD
    mdd = 0.0
    trades = []
    in_t = be = False
    dr = entry = sl = tp = dist = lot = active_sp = cur_day = None
    dt = dl = 0
    cur_l_streak = max_l_streak = 0
    cur_w_streak = max_w_streak = 0

    for i in range(5, len(df)):
        row, prev, ts = df.iloc[i], df.iloc[i - 1], df.index[i]
        if ts.date() != cur_day:
            cur_day, dt, dl = ts.date(), 0, 0

        if in_t:
            ep = res = None
            if dr == "L":
                if be_r is not None and not be and row["High"] >= entry + dist * be_r:
                    sl, be = entry + active_sp, True
                if row["Low"] <= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif row["High"] >= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (ep - entry) * lot
            else:
                if be_r is not None and not be and row["Low"] <= entry - dist * be_r:
                    sl, be = entry - active_sp, True
                if row["High"] >= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif row["Low"] <= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (entry - ep) * lot

            if ep is not None:
                comm = lot * COMM_PER_LOT_RT
                net = gross - comm
                bal += net
                peak = max(peak, bal)
                mdd = max(mdd, (peak - bal) / peak * 100.0)

                if res == "L":
                    dl += 1
                    cur_l_streak += 1
                    cur_w_streak = 0
                    max_l_streak = max(max_l_streak, cur_l_streak)
                elif res == "W":
                    cur_w_streak += 1
                    cur_l_streak = 0
                    max_w_streak = max(max_w_streak, cur_w_streak)

                trades.append((ts.strftime("%Y-%m"), ts.date(), res, net, comm))
                in_t = be = False
            continue

        t = ts.time()
        if not (NY_START <= t <= NY_END):
            continue
        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1000.0:
            continue
        sp = float(row["Spread"])
        if sp > MAX_SPREAD_NY:
            continue

        rec = df.iloc[i - 3:i]
        up = (
            row["Close"] > row["HTF_EMA200"]
            and row["Close"] > row["EMA200"]
            and row["EMA20"] > row["EMA50"]
            and row["EMA20"] > prev["EMA20"]
            and (rec["Low"] <= rec["EMA20"]).any()
            and (rec["Close"] >= rec["EMA50"]).all()
            and rec["RSI14"].min() > 45
            and row["Close"] > row["Open"]
            and row["Close"] > row["EMA20"]
        )
        dn = (
            row["Close"] < row["HTF_EMA200"]
            and row["Close"] < row["EMA200"]
            and row["EMA20"] < row["EMA50"]
            and row["EMA20"] < prev["EMA20"]
            and (rec["High"] >= rec["EMA20"]).any()
            and (rec["Close"] <= rec["EMA50"]).all()
            and rec["RSI14"].max() < 55
            and row["Close"] < row["Open"]
            and row["Close"] < row["EMA20"]
        )

        if up:
            d_sl = row["Close"] - (rec["Low"].min() - sp)
            if d_sl >= min_sl:
                lot = round((bal * RISK_PCT) / d_sl, 2)
                dr, entry, dist, active_sp = "L", row["Close"] + sp, d_sl, sp
                sl, tp, in_t, dt = entry - d_sl, entry + d_sl * rr, True, dt + 1
        elif dn:
            d_sl = (rec["High"].max() + sp) - row["Close"]
            if d_sl >= min_sl:
                lot = round((bal * RISK_PCT) / d_sl, 2)
                dr, entry, dist, active_sp = "S", row["Close"], d_sl, sp
                sl, tp, in_t, dt = entry + d_sl, entry - d_sl * rr, True, dt + 1

    tdf = pd.DataFrame(trades, columns=["mes", "dia", "r", "net", "comm"])
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    m = tdf.groupby("mes")["net"].agg(trades="count", neto="sum")
    pos_m = (m["neto"] > 0).sum()
    worst_day = tdf.groupby("dia")["net"].sum().min()

    print("\n" + "=" * 54)
    print(f"FINALISTA: {label} (10:00-13:00 NY)")
    print("=" * 54)
    print(f"Balance:      ${INITIAL_USD:,.2f} -> ${bal:,.2f} ({bal - INITIAL_USD:+,.2f})")
    print(f"PF: {pf:.2f} | Max DD: {mdd:.2f}% | Meses +: {pos_m}/{len(m)}")
    print(f"Comisiones:   ${tdf['comm'].sum():,.2f} | Peor día: ${worst_day:,.2f}")
    print(f"Rachas máx.:  {max_w_streak} W seguidas | {max_l_streak} L seguidas")
    print("-- Mensual --")
    print(m.to_string())


for cfg in CONFIGS:
    run_detail(*cfg)
