import glob
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.0035         # 0.35% por operación ($87.50)
COMM_PER_LOT_RT = 7.0
MAX_TRADES_PER_DAY = 2
MAX_LOSSES_PER_DAY = 2


def load_base(sym, calc_twap=False):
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


def add_emas(df, ef, em):
    out = df
    out["EF"] = out["Close"].ewm(span=ef, adjust=False).mean()
    out["EM"] = out["Close"].ewm(span=em, adjust=False).mean()
    return out


def sim_symbol(sym, df, mult, max_sp, min_sl, rr, atr_m, rsi_lo, rsi_hi, use_twap, ef=20, em=50):
    e_f = df["Close"].ewm(span=ef, adjust=False).mean().to_numpy()
    e_m = df["Close"].ewm(span=em, adjust=False).mean().to_numpy()
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy()
    twap = df["TWAP_D"].to_numpy() if use_twap else None
    e200 = df["EMA200"].to_numpy()
    h200 = df["HTF_EMA200"].to_numpy()
    rsi = df["RSI14"].to_numpy()
    atr = df["ATR14"].to_numpy()
    bar_rng = hig - low
    days = df.index.date
    idx = df.index

    trades = []
    in_t = False
    dr = entry = sl = tp = lot = cur_day = None
    dt = dl = 0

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
                net = gross - (lot * COMM_PER_LOT_RT)
                if res == "L":
                    dl += 1
                trades.append((idx[i], idx[i].year, net))
                in_t = False
            continue

        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY:
            continue
        sp = spr[i]
        if sp > max_sp or (atr_m > 0 and bar_rng[i] < atr[i] * atr_m):
            continue

        r_low, r_high = low[i - 3:i], hig[i - 3:i]
        r_cls, r_ef, r_em, r_rsi = cls[i - 3:i], e_f[i - 3:i], e_m[i - 3:i], rsi[i - 3:i]

        up = (
            cls[i] > h200[i] and cls[i] > e200[i] and e_f[i] > e_m[i]
            and e_f[i] > e_f[i - 1] and np.any(r_low <= r_ef)
            and np.all(r_cls >= r_em) and r_rsi.min() > rsi_lo
            and cls[i] > opn[i] and cls[i] > e_f[i]
        )
        dn = (
            cls[i] < h200[i] and cls[i] < e200[i] and e_f[i] < e_m[i]
            and e_f[i] < e_f[i - 1] and np.any(r_high >= r_ef)
            and np.all(r_cls <= r_em) and r_rsi.max() < rsi_hi
            and cls[i] < opn[i] and cls[i] < e_f[i]
        )

        if use_twap:
            not_ext = abs(cls[i] - twap[i]) <= 2.5 * atr[i]
            up = up and (cls[i] > twap[i]) and not_ext
            dn = dn and (cls[i] < twap[i]) and not_ext

        if up:
            d_sl = cls[i] - (r_low.min() - sp)
            if d_sl >= min_sl:
                lot = round((INITIAL_USD * RISK_PCT) / (d_sl * mult), 2)
                if lot > 0:
                    dr, entry = "L", cls[i] + sp
                    sl, tp, in_t, dt = entry - d_sl, entry + d_sl * rr, True, dt + 1
        elif dn:
            d_sl = (r_high.max() + sp) - cls[i]
            if d_sl >= min_sl:
                lot = round((INITIAL_USD * RISK_PCT) / (d_sl * mult), 2)
                if lot > 0:
                    dr, entry = "S", cls[i]
                    sl, tp, in_t, dt = entry + d_sl, entry - d_sl * rr, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "year", "net"])


def eval_portfolio(df_u, df_x, us30_sl=150.0, xau_sl=8.0, rr=2.0, atr_m=0.8, rsi_lo=45.0, rsi_hi=55.0, ef=20, em=50):
    t1 = sim_symbol("US30", df_u, 1.0, 5.0, us30_sl, rr, atr_m, rsi_lo, rsi_hi, True, ef, em)
    t2 = sim_symbol("XAUUSD", df_x, 100.0, 0.40, xau_sl, rr, atr_m, rsi_lo, rsi_hi, False, ef, em)
    tdf = pd.concat([t1, t2]).sort_values("ts").reset_index(drop=True)
    eq = INITIAL_USD + tdf["net"].cumsum()
    peak = eq.cummax().clip(lower=INITIAL_USD)
    dd = ((peak - eq) / peak * 100.0).max()
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    yp = (tdf.groupby("year")["net"].sum() > 0).sum()
    yt = tdf["year"].nunique()
    return len(tdf), round(pf, 2), round(dd, 2), round(tdf["net"].sum(), 0), f"{yp}/{yt}"


def show_block(title, items):
    print(f"\n--- {title} ---")
    rows = []
    for label, res in items:
        rows.append({"Valor": label, "N": res[0], "PF": res[1], "DD%": res[2], "Neto$": res[3], "Años+": res[4]})
    print(pd.DataFrame(rows).to_string(index=False))


print("Cargando US30 y XAUUSD...")
df_u = load_base("US30", calc_twap=True)
df_x = load_base("XAUUSD", calc_twap=False)

show_block("ATR mult (base = 0.8)", [
    (f"ATR {v}", eval_portfolio(df_u, df_x, atr_m=v)) for v in [0.0, 0.5, 0.65, 0.8, 0.95, 1.1]
])
show_block("RSI banda (base = 45/55)", [
    (f"RSI {lo}/{hi}", eval_portfolio(df_u, df_x, rsi_lo=lo, rsi_hi=hi))
    for lo, hi in [(40, 60), (42, 58), (45, 55), (47, 53), (48, 52)]
])
show_block("EMAs rapida/media (base = 20/50)", [
    (f"EMA {ef}/{em}", eval_portfolio(df_u, df_x, ef=ef, em=em))
    for ef, em in [(15, 40), (18, 45), (20, 50), (21, 55), (25, 60)]
])
show_block("Ratio R:R (base = 2.0)", [
    (f"RR {rr}", eval_portfolio(df_u, df_x, rr=rr)) for rr in [1.6, 1.8, 2.0, 2.2, 2.5]
])
show_block("US30 MinSL (base = 150)", [
    (f"SL {s}", eval_portfolio(df_u, df_x, us30_sl=s)) for s in [120, 135, 150, 165, 180]
])
show_block("XAUUSD MinSL (base = 8)", [
    (f"SL {s}", eval_portfolio(df_u, df_x, xau_sl=s)) for s in [6, 7, 8, 9, 10, 12]
])
