import glob
import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
SL_DEF = 45.0
TP_DEF = 10.0

# Combinaciones exactas de FondeoPol (sin GBPUSD si no esta el CSV)
COMBOS = [
    {"id": 3, "name": "NAS100/USTECH", "match": ["NAS100", "USTEC", "USTECH", "NDX", "US100", "NASDAQ"],
     "tf": 15, "dir": 1, "fD": True, "fW": True, "fM": False, "winA": 0, "winB": 1440, "sl": 45.0, "tp": 10.0, "pip": 1.0},
    {"id": 4, "name": "SPX500/US500", "match": ["SPX500", "US500", "SP500", "USA500"],
     "tf": 5, "dir": 2, "fD": False, "fW": False, "fM": True, "winA": 1140, "winB": 60, "sl": 45.0, "tp": 10.0, "pip": 1.0},
    {"id": 5, "name": "USDCHF", "match": ["USDCHF"],
     "tf": 5, "dir": 2, "fD": True, "fW": False, "fM": False, "winA": 570, "winB": 690, "sl": 45.0, "tp": 10.0, "pip": 0.0001},
    # Extra de referencia si quieres ver como responde en tus CSV actuales (US30 / XAUUSD)
    {"id": 91, "name": "US30 (adaptado)", "match": ["US30", "DJ30", "WS30"],
     "tf": 15, "dir": 1, "fD": True, "fW": True, "fM": False, "winA": 0, "winB": 1440, "sl": 45.0, "tp": 10.0, "pip": 1.0},
    {"id": 92, "name": "XAUUSD (adaptado)", "match": ["XAUUSD", "GOLD"],
     "tf": 15, "dir": 1, "fD": True, "fW": True, "fM": False, "winA": 0, "winB": 1440, "sl": 45.0, "tp": 10.0, "pip": 0.1},
]


def find_csvs(match_keys):
    all_files = sorted(glob.glob(os.path.join(BASE_DIR, "*_5m.csv")))
    out = []
    for f in all_files:
        base = re.sub(r"[^A-Z0-9]", "", os.path.basename(f).upper())
        if any(k in base for k in match_keys):
            out.append(f)
    return out


def in_win(m, a, b):
    if a == b or (a == 0 and b >= 1440):
        return True
    if a < b:
        return a <= m < b
    return m >= a or m < b


def r8(x):
    return round(x * 1e8) / 1e8


def compute_indicators(h, l, c):
    n = len(c)
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i], c[i - 1]) - min(l[i], c[i - 1])

    # ATR SMA exacto del JS (atrAt)
    cs = np.concatenate(([0.0], np.cumsum(tr)))
    st2 = np.full(n, np.nan)
    st3 = np.full(n, np.nan)
    a2 = 2147483647.0
    a3 = 2147483647.0

    for i in range(n):
        cp = c[i - 1] if i > 0 else c[i]
        ci = c[i]
        mid = (h[i] + l[i]) / 2.0

        if i >= 23:
            atr24 = round((cs[i + 1] - cs[i - 23]) / 24.0 * 1e6) / 1e6
            up, dn = mid + 9.1 * atr24, mid - 9.1 * atr24
            if ci > a2 and cp <= a2: a2 = dn
            elif ci < a2 and cp >= a2: a2 = up
            elif a2 < dn: a2 = dn
            elif a2 > up: a2 = up
        st2[i] = round(a2 * 1e6) / 1e6

        if i >= 11:
            atr12 = round((cs[i + 1] - cs[i - 11]) / 12.0 * 1e6) / 1e6
            up, dn = mid + 2.6 * atr12, mid - 2.6 * atr12
            if ci > a3 and cp <= a3: a3 = dn
            elif ci < a3 and cp >= a3: a3 = up
            elif a3 < dn: a3 = dn
            elif a3 > up: a3 = up
        st3[i] = round(a3 * 1e6) / 1e6

    # ADX(40) exacto del JS
    P = 40
    adx = np.zeros(n)
    strr = h[0] - l[0]
    sdp = 0.0
    sdm = 0.0
    adx_prev = 0.0
    for i in range(1, n):
        tr0 = h[i] - l[i]
        dHH = r8(h[i] - h[i - 1])
        dLL = r8(l[i - 1] - l[i])
        dHC = r8(h[i] - c[i - 1])
        dLC = r8(l[i] - c[i - 1])
        tr_i = max(abs(dLC), max(tr0, abs(dHC)))
        dmp = max(dHH, 0.0) if dHH > dLL else 0.0
        dmm = max(dLL, 0.0) if dLL > dHH else 0.0
        if i < P:
            strr = r8(strr + tr_i)
            sdp += dmp
            sdm += dmm
        else:
            strr = r8(strr - strr / P + tr_i)
            sdp = sdp - sdp / P + dmp
            sdm = sdm - sdm / P + dmm
        pdi = 100.0 * (0.0 if strr == 0 else sdp / strr)
        ndi = 100.0 * (0.0 if strr == 0 else sdm / strr)
        s = r8(pdi + ndi)
        v = 50.0 if s == 0 else ((P - 1) * adx_prev + 100.0 * abs(pdi - ndi) / s) / P
        adx_prev = v
        adx[i] = round(v * 1e6) / 1e6

    return st2, st3, adx


def mono(arr, idx, bars, shift, up):
    # Replica exacto de Series.mono(v, bars, shift, up)
    start = idx - (bars + shift - 1)
    if start < 0:
        return False
    prev = arr[start]
    if prev == 0 or prev >= 2147483647 or np.isnan(prev):
        return False
    once = False
    for j in range(1, bars):
        cur = arr[start + j]
        if cur == 0 or cur >= 2147483647 or np.isnan(cur):
            return False
        if up:
            if cur < prev: return False
            if cur > prev: once = True
        else:
            if cur > prev: return False
            if cur < prev: once = True
        prev = cur
    return once


def run_combo(cb, files, sp_mult=1.0, stop_day=1, max_open=1):
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    if cb["tf"] == 5:
        df = df5[["Open", "High", "Low", "Close", "Spread"]].dropna()
    else:
        df = df5.resample(f"{cb['tf']}min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Spread": "mean"
        }).dropna()

    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy() * sp_mult

    # Hora servidor = NY + 7h (exacto al JS serverKeys)
    ny_idx = df.index
    srv_idx = ny_idx + pd.Timedelta(hours=7)
    srv_days = srv_idx.normalize().asi8 // (86400 * 10**9)
    srv_weeks = (srv_days + 3) // 7
    srv_months = srv_idx.year.to_numpy() * 12 + srv_idx.month.to_numpy()
    ny_mins = (ny_idx.hour * 60 + ny_idx.minute).to_numpy()

    st2, st3, adx = compute_indicators(hig, low, cls)

    sl_d = cb["sl"] * cb["pip"]
    tp_d = cb["tp"] * cb["pip"]
    r_win = cb["tp"] / cb["sl"]  # +0.2222R por ganadora

    open_d = open_w = open_m = np.nan
    pk_d = pk_w = pk_m = -1
    loss_day = -1

    in_t = False
    side = -1
    entry = sl = tp = 0.0
    trades = []

    for i in range(len(df)):
        if srv_days[i] != pk_d:
            pk_d, open_d = srv_days[i], opn[i]
        if srv_weeks[i] != pk_w:
            pk_w, open_w = srv_weeks[i], opn[i]
        if srv_months[i] != pk_m:
            pk_m, open_m = srv_months[i], opn[i]

        if in_t:
            r_res = None
            if side == 1:  # BUY
                if low[i] <= sl: r_res = -1.0
                elif hig[i] >= tp: r_res = r_win
            else:  # SELL
                if hig[i] >= sl: r_res = -1.0
                elif low[i] <= tp: r_res = r_win
            if r_res is not None:
                if r_res < 0:
                    loss_day = srv_days[i]
                trades.append((ny_idx[i], r_res))
                in_t = False
            if max_open == 1:
                continue

        if i < 120:
            continue
        m = ny_mins[i]
        if in_win(m, 1020, 1110):  # Rollover 17:00-18:30 NY
            continue
        if not in_win(m, cb["winA"], cb["winB"]):
            continue
        if stop_day == 1 and loss_day == srv_days[i]:
            continue

        c1 = cls[i]
        for sd in (0, 1):  # 0=SELL, 1=BUY
            if cb["dir"] != 2 and cb["dir"] != sd:
                continue
            sell = (sd == 0)
            if not (mono(st2, i, 2, 4, sell) and mono(adx, i, 4, 3, True) and mono(st3, i, 2, 6, sell)):
                continue
            if cb["fD"] and (not (c1 < open_d) if sell else not (c1 > open_d)):
                continue
            if cb["fW"] and (not (c1 < open_w) if sell else not (c1 > open_w)):
                continue
            if cb["fM"] and (not (c1 < open_m) if sell else not (c1 > open_m)):
                continue

            sp = spr[i]
            if sell:
                entry = c1
                sl, tp = entry + sl_d, entry - tp_d
            else:
                entry = c1 + sp
                sl, tp = entry - sl_d, entry + tp_d
            side, in_t = sd, True
            break

    return pd.DataFrame(trades, columns=["ts", "r_net"])


print("Escaneando CSVs en ~/proyectos/ ...")
for sp_label, sp_m in [("Spread Base (1.0x)", 1.0), ("Spread Cent (1.8x)", 1.8)]:
    print("\n" + "=" * 72)
    print(f"FONDEOPOL v5.02 (1 open, stop/dia) | SL 45 / TP 10 | {sp_label}")
    print("=" * 72)
    found_any = False
    for cb in COMBOS:
        files = find_csvs(cb["match"])
        if not files:
            continue
        found_any = True
        tdf = run_combo(cb, files, sp_mult=sp_m, stop_day=1, max_open=1)
        if tdf.empty:
            print(f"{cb['name']:<18} | Sin trades")
            continue
        wr = (tdf["r_net"] > 0).mean() * 100.0
        gp = tdf.loc[tdf["r_net"] > 0, "r_net"].sum()
        gl = abs(tdf.loc[tdf["r_net"] < 0, "r_net"].sum())
        pf = gp / gl if gl > 0 else 0.0
        print(
            f"{cb['name']:<18} | N={len(tdf):4d} | WR={wr:5.1f}% (eq 81.8%) | "
            f"Exp={tdf['r_net'].mean():+.3f}R | PF={pf:.2f} | Sum={tdf['r_net'].sum():+6.1f}R"
        )
    if not found_any:
        print("No se encontraron archivos *_5m.csv compatibles.")
