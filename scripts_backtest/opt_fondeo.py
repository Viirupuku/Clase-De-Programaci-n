import glob, os
from datetime import time
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/proyectos")

def load_sym(sym):
    files = sorted(glob.glob(os.path.join(BASE, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp") for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")
    d15 = df5.resample("15min").agg({"Open":"first","High":"max","Low":"min","Close":"last","Spread":"mean"}).dropna()
    d1h = df5.resample("1h").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
    pc = d15["Close"].shift(1)
    tr = pd.concat([d15["High"]-d15["Low"], (d15["High"]-pc).abs(), (d15["Low"]-pc).abs()], axis=1).max(axis=1)
    d15["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d15["E20"] = d15["Close"].ewm(span=20, adjust=False).mean()
    d15["E50"] = d15["Close"].ewm(span=50, adjust=False).mean()
    d15["H200"] = d1h["Close"].ewm(span=200, adjust=False).mean().shift(1).reindex(d15.index, method="ffill")
    h1, l1, c1 = d1h["High"].to_numpy(), d1h["Low"].to_numpy(), d1h["Close"].to_numpy()
    f1h = np.zeros(len(d1h), dtype=np.int8)
    bl = bh = sl = sh = np.nan; ba = sa = 999
    for i in range(2, len(d1h)):
        ba += 1; sa += 1
        if not np.isnan(bl) and (c1[i] < bl or ba > 24): bl = bh = np.nan
        if not np.isnan(sh) and (c1[i] > sh or sa > 24): sl = sh = np.nan
        if l1[i] > h1[i-2]: bl, bh, ba = h1[i-2], l1[i], 0
        elif h1[i] < l1[i-2]: sl, sh, sa = h1[i], l1[i-2], 0
        hb, hs = not np.isnan(bl), not np.isnan(sl)
        f1h[i] = (1 if ba < sa else -1) if (hb and hs) else (1 if hb else (-1 if hs else 0))
    d15["FVG1H"] = pd.Series(f1h, index=d1h.index).shift(1).reindex(d15.index, method="ffill").fillna(0).astype(np.int8)
    return d15.dropna()

def run_atr(df, sym, min_sl, max_sl, rr=2.5):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    atr, e20, e50, h200 = df["ATR"].to_numpy(), df["E20"].to_numpy(), df["E50"].to_numpy(), df["H200"].to_numpy()
    spr, times, days, idx = df["Spread"].to_numpy(), df.index.time, df.index.date, df.index
    tr, in_t, day, dt, dl = [], False, None, 0, 0
    dr = ep = sl = tp = dist = 0.0; op_ts = None
    for i in range(2, len(df)):
        if days[i] != day: day, dt, dl = days[i], 0, 0
        if in_t:
            r = (-1.0 if l[i]<=sl else ((tp-ep)/dist if h[i]>=tp else None)) if dr==1 else (-1.0 if h[i]>=sl else ((ep-tp)/dist if l[i]<=tp else None))
            if r is not None:
                if r < 0: dl += 1
                tr.append((op_ts, idx[i], sym, "ATR", r)); in_t = False
            continue
        if not (time(8,0) <= times[i] <= time(12,30)) or dt >= 2 or dl >= 1 or (h[i]-l[i]) < atr[i]*1.2: continue
        sp = spr[i]
        if c[i]>h200[i] and e20[i]>e50[i] and c[i]>o[i]:
            e, s = c[i]+sp, l[i]-sp; d = e-s
            if min_sl <= d <= max_sl and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt, op_ts = 1, e, d, s, e+d*rr, True, dt+1, idx[i]
        elif c[i]<h200[i] and e20[i]<e50[i] and c[i]<o[i]:
            e, s = c[i], h[i]+sp; d = s-e
            if min_sl <= d <= max_sl and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt, op_ts = -1, e, d, s, e-d*rr, True, dt+1, idx[i]
    return tr

def run_fvg(df, sym, mg, min_sl, max_sl, rr=3.0):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    spr, f1h, h200 = df["Spread"].to_numpy(), df["FVG1H"].to_numpy(), df["H200"].to_numpy()
    times, days, idx = df.index.time, df.index.date, df.index
    tr, in_t, day, dt, dl = [], False, None, 0, 0
    dr = ep = sl = tp = dist = 0.0; op_ts = None
    bl = bh = szl = szh = np.nan; ba = sa = 999
    for i in range(3, len(df)):
        if days[i] != day: day, dt, dl = days[i], 0, 0
        ba += 1; sa += 1
        if in_t:
            r = (-1.0 if l[i]<=sl else ((tp-ep)/dist if h[i]>=tp else None)) if dr==1 else (-1.0 if h[i]>=sl else ((ep-tp)/dist if l[i]<=tp else None))
            if r is not None:
                if r < 0: dl += 1
                tr.append((op_ts, idx[i], sym, "FVG", r)); in_t = False
            continue
        if l[i-1] > h[i-3] and (l[i-1]-h[i-3]) >= mg: bl, bh, ba = h[i-3], l[i-1], 0
        if h[i-1] < l[i-3] and (l[i-3]-h[i-1]) >= mg: szl, szh, sa = h[i-1], l[i-3], 0
        if not np.isnan(bl) and (c[i-1] < bl or ba > 16): bl = bh = np.nan
        if not np.isnan(szh) and (c[i-1] > szh or sa > 16): szl = szh = np.nan
        if not (time(8,0) <= times[i] <= time(12,30)) or dt >= 2 or dl >= 1: continue
        sp = spr[i]
        if f1h[i]==1 and c[i]>h200[i] and not np.isnan(bl) and l[i]<=bh and c[i]>bl and c[i]>o[i]:
            e, s = c[i]+sp, min(bl,l[i])-sp; d = e-s
            if min_sl <= d <= max_sl and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt, op_ts = 1, e, d, s, e+d*rr, True, dt+1, idx[i]; bl = bh = np.nan
        elif f1h[i]==-1 and c[i]<h200[i] and not np.isnan(szh) and h[i]>=szl and c[i]<szh and c[i]<o[i]:
            e, s = c[i], max(szh,h[i])+sp; d = s-e
            if min_sl <= d <= max_sl and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt, op_ts = -1, e, d, s, e-d*rr, True, dt+1, idx[i]; szl = szh = np.nan
    return tr

def sim(label, trades, rk_atr, rk_fvg, dyn=False, max_open=2, cap_day=-0.01):
    df = pd.DataFrame(trades, columns=["op","cl","sym","mod","r"]).sort_values("op").reset_index(drop=True)
    bal = peak = 25000.0; mdd = 0.0; active = []; cur_day = None; day_pnl = 0.0
    kept_r = []
    for row in df.itertuples():
        d = row.op.date()
        if d != cur_day: cur_day, day_pnl = d, 0.0
        active = [a for a in active if a[1] > row.op]
        if day_pnl <= cap_day or len(active) >= max_open: continue
        if row.sym == "XAUUSD" and any(a[0] == "XAUUSD" for a in active): continue
        rk = rk_atr if row.mod == "ATR" else rk_fvg
        if dyn and (peak - bal)/peak >= 0.04: rk *= 0.5
        active.append((row.sym, row.cl))
        pnl = rk * row.r
        day_pnl += pnl
        bal += bal * pnl
        peak = max(peak, bal)
        mdd = max(mdd, (peak - bal)/peak * 100.0)
        kept_r.append(row.r)
    kr = np.array(kept_r)
    gp, gl = kr[kr>0].sum(), abs(kr[kr<0].sum())
    pf = gp/gl if gl>0 else 0.0
    pct_pm = ((bal/25000.0)**(1/84.0) - 1)*100.0
    f1 = (8.0/pct_pm) if pct_pm > 0 else 999
    print(f"{label:<28} | N={len(kr):4d} | Exp={kr.mean():+.3f}R | PF={pf:.2f} | DD={mdd:4.1f}% | +%/m={pct_pm:.2f}% | F1~{f1:4.1f}m | Fin=${bal:,.0f}")

print("Cargando US30, USTEC, XAUUSD (Raw 1.0x)...")
du, dn, dx = load_sym("US30"), load_sym("USTEC"), load_sym("XAUUSD")
t_x_atr = run_atr(dx, "XAUUSD", 3.0, 25.0, 2.5)
t_u_atr = run_atr(du, "US30", 40.0, 300.0, 2.5)
t_n_fvg = run_fvg(dn, "USTEC", 2.0, 15.0, 150.0, 3.0)
t_x_fvg = run_fvg(dx, "XAUUSD", 0.3, 3.0, 25.0, 3.0)

print("\n=== OPTIMIZACION FONDEO $25k (Raw 1.0x | tope dia -1.0%) ===")
sim("Base (0.35/0.25) todo",        t_x_atr+t_u_atr+t_n_fvg+t_x_fvg, 0.0035, 0.0025, False)
sim("Base + Din(-4%)",              t_x_atr+t_u_atr+t_n_fvg+t_x_fvg, 0.0035, 0.0025, True)
sim("Sin FVG XAU (0.35/0.25)",      t_x_atr+t_u_atr+t_n_fvg,         0.0035, 0.0025, False)
sim("Sin FVG XAU + Din(-4%)",       t_x_atr+t_u_atr+t_n_fvg,         0.0035, 0.0025, True)
sim("Sin FVG XAU (0.25/0.25)",      t_x_atr+t_u_atr+t_n_fvg,         0.0025, 0.0025, False)
sim("Sin FVG XAU (0.20/0.20)+Din",  t_x_atr+t_u_atr+t_n_fvg,         0.0020, 0.0020, True)
sim("Solo ATR15 (0.25%)",           t_x_atr+t_u_atr,                 0.0025, 0.0,    False)
sim("Solo FVG USTEC (0.35%)",       t_n_fvg,                         0.0,    0.0035, False)
