import argparse
import os
import random
import pandas as pd
import numpy as np

def detectar_columnas_diarias(df):
    cols = {c.lower(): c for c in df.columns}
    col_fecha = None
    for k in ("fecha_ny", "fecha", "date", "dia", "day", "entry_time", "time", "timestamp"):
        if k in cols:
            col_fecha = cols[k]
            break
    col_r = None
    for k in ("r_dia_con_freno", "r_freno", "r_con_freno", "r_net", "pnl_r", "r", "resultado_r", "r_total"):
        if k in cols:
            col_r = cols[k]
            break
    if col_fecha is None or col_r is None:
        raise ValueError(f"Columnas no detectadas. Disponibles: {list(df.columns)}")
    return col_fecha, col_r

def cargar_r_diario(csv_path, tope_loss_r=-2.0, tope_win_r=4.0, comision_r=0.0, min_trades=0):
    df = pd.read_csv(csv_path)
    col_fecha, col_r = detectar_columnas_diarias(df)
    df["_fecha"] = pd.to_datetime(df[col_fecha], errors="coerce").dt.date
    df = df.dropna(subset=["_fecha"])
    if min_trades > 0 and "trades_tomados" in df.columns:
        df = df[df["trades_tomados"].fillna(0) >= min_trades]
    diario = df.groupby("_fecha", sort=True)[col_r].sum().astype(float)
    # Aplicar freno diario, tope opcional de consistencia y comisiones estimadas
    diario = diario.clip(lower=tope_loss_r, upper=tope_win_r) - comision_r
    return diario

def simular_eval(dias_r, risk_usd=100.0, meta_base=1250.0, mll=1000.0, consistencia=0.40):
    pnl = 0.0
    pico = 0.0
    piso = -mll
    mejor_dia = 0.0
    dias = 0
    for r in dias_r:
        dias += 1
        d = r * risk_usd
        pnl += d
        if d > mejor_dia:
            mejor_dia = d
        # Regla de Max Loss Limit EOD trailing (se bloquea al llegar a 0 / break-even)
        if pnl > pico:
            pico = pnl
            piso = min(0.0, pico - mll)
        if pnl <= piso:
            return "QUIEBRA", dias, pnl
        # Regla de consistencia: la meta efectiva es el mayor entre $1,250 y mejor_dia / 0.40
        meta_efectiva = max(meta_base, mejor_dia / consistencia) if consistencia else meta_base
        if pnl >= meta_efectiva:
            return "PASA", dias, pnl
    return "EN_CURSO", dias, pnl

def simular_funded(dias_r, risk_usd=100.0, mll=1000.0, min_dias_profit=5, min_profit_dia=100.0):
    pnl = 0.0
    pico = 0.0
    piso = -mll
    dias_validos = 0
    dias = 0
    for r in dias_r:
        dias += 1
        d = r * risk_usd
        pnl += d
        if d >= min_profit_dia:
            dias_validos += 1
        if pnl > pico:
            pico = pnl
            piso = min(0.0, pico - mll)
        if pnl <= piso:
            return "QUIEBRA", dias, pnl
        if dias_validos >= min_dias_profit and pnl > 0:
            return "RETIRO", dias, pnl
    return "EN_CURSO", dias, pnl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Ruta a auditoria_lucid_2r.csv")
    ap.add_argument("--r-usd", type=float, default=100.0, help="Valor de 1R en USD")
    ap.add_argument("--tope-loss-r", type=float, default=-2.0, help="Freno diario en R (ej. -1.5 o -2.0)")
    ap.add_argument("--tope-win-r", type=float, default=4.0, help="Tope diario en R (+4R = $400)")
    ap.add_argument("--min-trades", type=int, default=0, help="Filtra días con al menos N trades_tomados")
    ap.add_argument("--comision-r", type=float, default=0.05, help="Descuento estimado por comisiones/slippage en R por día")
    ap.add_argument("--sims", type=int, default=5000, help="Número de simulaciones Monte Carlo")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"No existe: {args.csv}")

    diario = cargar_r_diario(args.csv, tope_loss_r=args.tope_loss_r, tope_win_r=args.tope_win_r, comision_r=args.comision_r, min_trades=args.min_trades)
    vals = diario.values.tolist()

    print(f"=== LUCID 25K FLEX | 1R=${args.r_usd:.0f} | Freno={args.tope_loss_r}R | Win=+{args.tope_win_r}R | MinTrades={args.min_trades} | Comision=-{args.comision_r}R/dia ===")
    print(f"Días operativos en CSV: {len(vals)} | Media diaria: {np.mean(vals):.3f}R | Win rate diario: {np.mean([v>0 for v in vals])*100:.1f}%")

    # 1. Backtest cronológico (ventanas deslizantes empezando en cada día)
    res_eval = [simular_eval(vals[i:], risk_usd=args.r_usd) for i in range(len(vals))]
    pasa_c = sum(1 for r, _, _ in res_eval if r == "PASA")
    quie_c = sum(1 for r, _, _ in res_eval if r == "QUIEBRA")
    tot_c = pasa_c + quie_c
    dias_pasa_c = [d for r, d, _ in res_eval if r == "PASA"]

    print("\n--- 1. CRONOLÓGICO REAL (iniciando en cada fecha del CSV) ---")
    if tot_c > 0:
        print(f"EVAL PASA:   {pasa_c}/{tot_c} ({pasa_c/tot_c*100:.1f}%) | Mediana días: {np.median(dias_pasa_c):.0f} hábiles")
        print(f"EVAL QUIEBRA:{quie_c}/{tot_c} ({quie_c/tot_c*100:.1f}%)")

    # 2. Monte Carlo
    random.seed(42)
    eval_pasa = eval_quie = fund_ret = fund_quie = 0
    mc_dias_eval, mc_dias_fund = [], []
    for _ in range(args.sims):
        muestra = random.choices(vals, k=120)
        re, de, _ = simular_eval(muestra, risk_usd=args.r_usd)
        if re == "PASA":
            eval_pasa += 1
            mc_dias_eval.append(de)
            muestra_f = random.choices(vals, k=120)
            rf, df_d, _ = simular_funded(muestra_f, risk_usd=args.r_usd)
            if rf == "RETIRO":
                fund_ret += 1
                mc_dias_fund.append(df_d)
            elif rf == "QUIEBRA":
                fund_quie += 1
        elif re == "QUIEBRA":
            eval_quie += 1

    print(f"\n--- 2. MONTE CARLO ({args.sims} corridas) ---")
    print(f"Prob. PASAR EVAL:           {eval_pasa/args.sims*100:.1f}% (Mediana: {np.median(mc_dias_eval) if mc_dias_eval else 0:.0f} días hábiles)")
    print(f"Prob. QUEMAR EVAL:          {eval_quie/args.sims*100:.1f}%")
    if eval_pasa > 0:
        print(f"Prob. RETIRO (si pasas):    {fund_ret/eval_pasa*100:.1f}% (Mediana: {np.median(mc_dias_fund) if mc_dias_fund else 0:.0f} días hábiles)")
    print(f"Prob. TOTAL (Eval -> Retiro): {fund_ret/args.sims*100:.1f}%")

if __name__ == "__main__":
    main()
