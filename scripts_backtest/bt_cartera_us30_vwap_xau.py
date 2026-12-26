import glob
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
COMM_PER_LOT_RT = 7.0
MAX_TRADES_PER_DAY = 2
MAX_LOSSES_PER_DAY = 2


def load_1h(sym, calc_twap=False):
    files = sorted(glob.glob(os.path.join(BASE_DIR, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    agg_dict = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Spread": "mean",
    }
    if calc_twap:
        tp5 = (df5["High"] + df5["Low"] + df5["Close"]) / 3.0
        df5["TWAP_D"] = tp5.groupby(df5.index.date).expanding().mean().reset_index(level=0, drop=True)
        agg_dict["TWAP_D"] = "last"

    df = df5.resample("1h").agg(agg_dict).dropna()

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    d = df["Close"].diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

    pc = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - pc).abs(),
        (df["Low"] - pc).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    htf = df5["Close"].resample("4h").last().dropna()
    df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
    return df.dropna()


def get_trades(sym, df, mult, max_sp, min_sl, rr, risk_pct, use_twap=False):
    bal = INITIAL_USD
    trades = []
    in_t = False
    dr = entry = sl = tp = lot = cur_day = None
    dt = dl = 0

    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy()
    twap = df["TWAP_D"].to_numpy() if use_twap else None
    e20 = df["EMA20"].to_numpy()
    e50 = df["EMA50"].to_numpy()
    e200 = df["EMA200"].to_numpy()
    h200 = df["HTF_EMA200"].to_numpy()
    rsi = df["RSI14"].to_numpy()
    atr = df["ATR14"].to_numpy()
    bar_rng = hig - low
    days = df.index.date
    idx = df.index

    for i in range(5, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            ep = res = None
            if dr == "L":
                if low[i] <= sl:
                    ep, res = sl, "L"
                elif hig[i] >= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (ep - entry) * lot * mult
            else:
                if hig[i] >= sl:
                    ep, res = sl, "L"
                elif low[i] <= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (entry - ep) * lot * mult

            if ep is not None:
                comm = lot * COMM_PER_LOT_RT
                net = gross - comm
                if res == "L":
                    dl += 1
                trades.append((idx[i], sym, idx[i].year, res, net, comm))
                in_t = False
            continue

        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY:
            continue
        sp = spr[i]
        if sp > max_sp or bar_rng[i] < atr[i] * 0.8:
            continue

        r_low, r_high = low[i - 3:i], hig[i - 3:i]
        r_cls, r_e20, r_e50, r_rsi = cls[i - 3:i], e20[i - 3:i], e50[i - 3:i], rsi[i - 3:i]

        up = (
            cls[i] > h200[i] and cls[i] > e200[i] and e20[i] > e50[i]
            and e20[i] > e20[i - 1] and np.any(r_low <= r_e20)
            and np.all(r_cls >= r_e50) and r_rsi.min() > 45.0
            and cls[i] > opn[i] and cls[i] > e20[i]
        )
        dn = (
            cls[i] < h200[i] and cls[i] < e200[i] and e20[i] < e50[i]
            and e20[i] < e20[i - 1] and np.any(r_high >= r_e20)
            and np.all(r_cls <= r_e50) and r_rsi.max() < 55.0
            and cls[i] < opn[i] and cls[i] < e20[i]
        )

        if use_twap:
            not_ext = abs(cls[i] - twap[i]) <= 2.5 * atr[i]
            up = up and (cls[i] > twap[i]) and not_ext
            dn = dn and (cls[i] < twap[i]) and not_ext

        if up:
            d_sl = cls[i] - (r_low.min() - sp)
            if d_sl >= min_sl:
                lot = round((bal * risk_pct) / (d_sl * mult), 2)
                if lot > 0:
                    dr, entry = "L", cls[i] + sp
                    sl, tp, in_t, dt = entry - d_sl, entry + d_sl * rr, True, dt + 1
        elif dn:
            d_sl = (r_high.max() + sp) - cls[i]
            if d_sl >= min_sl:
                lot = round((bal * risk_pct) / (d_sl * mult), 2)
                if lot > 0:
                    dr, entry = "S", cls[i]
                    sl, tp, in_t, dt = entry + d_sl, entry - d_sl * rr, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "sym", "year", "res", "net", "comm"])


print("Cargando US30 (con TWAP) y XAUUSD (sin VWAP)...")
df_us30 = load_1h("US30", calc_twap=True)
df_xau = load_1h("XAUUSD", calc_twap=False)

for label, risk, xau_sl in [
    ("0.35% c/u | US30 TWAP+2.5 + XAU SL>=8",  0.0035, 8.0),
    ("0.40% c/u | US30 TWAP+2.5 + XAU SL>=8",  0.0040, 8.0),
    ("0.50% c/u | US30 TWAP+2.5 + XAU SL>=8",  0.0050, 8.0),
]:
    t1 = get_trades("US30", df_us30, 1.0, 5.0, 150.0, 2.0, risk, use_twap=True)
    t2 = get_trades("XAUUSD", df_xau, 100.0, 0.40, xau_sl, 2.0, risk, use_twap=False)
    tdf = pd.concat([t1, t2]).sort_values("ts").reset_index(drop=True)

    eq = INITIAL_USD + tdf["net"].cumsum()
    peak = eq.cummax().clip(lower=INITIAL_USD)
    dd = ((peak - eq) / peak * 100.0).max()
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    net = tdf["net"].sum()

    print("\n" + "=" * 64)
    print(f"CARTERA: {label}")
    print("=" * 64)
    print(f"Trades: {len(tdf)} | PF: {pf:.2f} | Max DD: {dd:.2f}% | Neto: ${net:+,.2f} | Comm: ${tdf['comm'].sum():,.2f}")
    print(f"Prom. anual: ${net/7:+,.2f} | 3 cuentas $25k (80% split): ${(net/84)*3*0.80:,.2f}/mes")

    piv = tdf.pivot_table(index="year", columns="sym", values="net", aggfunc="sum", fill_value=0.0)
    piv["TOTAL"] = piv.sum(axis=1)
    piv["AÑO+"] = np.where(piv["TOTAL"] > 0, "OK", "NEG")
    print("\nDesglose anual ($):")
    print(piv.round(2).to_string())
    print(f"Años positivos totales: {(piv['TOTAL'] > 0).sum()}/{len(piv)}")
