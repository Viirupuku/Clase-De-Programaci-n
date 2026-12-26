p = "/data/data/com.termux/files/home/proyectos/backtest_rsi_1m_ny_asia.py"
txt = open(p, encoding="utf-8").read()

old_block = '''def backtest_session(df: pd.DataFrame, target_session: str, cfg: dict):
    trades, pos, cooldown = [], None, 0
    for i in range(1, len(df)):
        sig, bar = df.iloc[i - 1], df.iloc[i]
        if pos is not None:
            exit_price, reason = None, None
            if pos["side"] == "BUY":
                if bar["low"] <= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif bar["high"] >= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            else:
                if bar["high"] >= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif bar["low"] <= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            if exit_price is not None:
                raw = (exit_price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - exit_price)
                trades.append({"net_points": raw - cfg["spread_points"], "reason": reason})
                pos, cooldown = None, cfg["cooldown_bars"]
            continue

        if cooldown > 0:
            cooldown -= 1; continue

        if bar["session"] != target_session:
            continue

        atr = float(sig["atr"])
        if pd.isna(sig["rsi"]) or pd.isna(atr) or atr <= 0:
            continue
        if sig["rsi"] <= cfg["rsi_buy_touch"]:
            side = "BUY"
        elif sig["rsi"] >= cfg["rsi_sell_touch"]:
            side = "SELL"
        else:
            continue

        risk = atr * cfg["sl_atr_mult"]
        reward = risk * cfg["rr"]
        entry = float(bar["open"])
        pos = {
            "side": side, "entry": entry,
            "sl": entry - risk if side == "BUY" else entry + risk,
            "tp": entry + reward if side == "BUY" else entry - reward,
        }
    return pd.DataFrame(trades)'''

new_block = '''def backtest_session(df: pd.DataFrame, target_session: str, cfg: dict):
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    rsis = df["rsi"].to_numpy()
    atrs = df["atr"].to_numpy()
    sess = df["session"].to_numpy()
    spread = cfg["spread_points"]
    buy_t, sell_t = cfg["rsi_buy_touch"], cfg["rsi_sell_touch"]
    sl_m, rr, cd_bars = cfg["sl_atr_mult"], cfg["rr"], cfg["cooldown_bars"]

    trades, pos, cooldown = [], None, 0
    for i in range(1, len(df)):
        hi, lo, op = highs[i], lows[i], opens[i]
        if pos is not None:
            exit_price, reason = None, None
            if pos["side"] == "BUY":
                if lo <= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif hi >= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            else:
                if hi >= pos["sl"]: exit_price, reason = pos["sl"], "SL"
                elif lo <= pos["tp"]: exit_price, reason = pos["tp"], "TP"
            if exit_price is not None:
                raw = (exit_price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - exit_price)
                trades.append({"net_points": raw - spread, "reason": reason})
                pos, cooldown = None, cd_bars
            continue

        if cooldown > 0:
            cooldown -= 1; continue
        if sess[i] != target_session:
            continue

        rsi_prev, atr_prev = rsis[i - 1], atrs[i - 1]
        if np.isnan(rsi_prev) or np.isnan(atr_prev) or atr_prev <= 0:
            continue
        if rsi_prev <= buy_t: side = "BUY"
        elif rsi_prev >= sell_t: side = "SELL"
        else: continue

        risk = atr_prev * sl_m
        reward = risk * rr
        pos = {
            "side": side, "entry": op,
            "sl": op - risk if side == "BUY" else op + risk,
            "tp": op + reward if side == "BUY" else op - reward,
        }
    return pd.DataFrame(trades)'''

assert old_block in txt, "No se encontró el bloque exacto"
txt = txt.replace(old_block, new_block, 1)
txt = txt.replace(
    'df["session"] = df["time"].apply(session_label)',
    'mins = df["time"].dt.hour.to_numpy() * 60 + df["time"].dt.minute.to_numpy()\n    df["session"] = np.where((mins >= 570) & (mins < 960), "NY", np.where((mins >= 1140) | (mins < 180), "ASIA", "OTHER"))'
)
open(p, "w", encoding="utf-8").write(txt)
print("Parche aplicado.")
