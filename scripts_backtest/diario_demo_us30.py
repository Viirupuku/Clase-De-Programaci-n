import csv
import os
from datetime import datetime

FILE = os.path.expanduser("~/proyectos/trades_demo.csv")
INITIAL_BALANCE = 50.0  # Cambia si tu demo arranca en otro monto
FIELDS = ["fecha", "sesion", "dir", "sl_pts", "spread", "slippage", "res", "pnl", "nota"]

def ensure_file():
    if not os.path.exists(FILE):
        with open(FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

def load_trades():
    ensure_file()
    with open(FILE, "r", newline="") as f:
        return list(csv.DictReader(f))

def add_trade():
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    sesion = input("Sesión (NY/ASIA) [NY]: ").strip().upper() or "NY"
    direction = input("Dirección (L/S) [L]: ").strip().upper() or "L"
    sl_pts = float(input("SL en puntos (ej. 60): ").strip() or 0)
    spread = float(input("Spread real en pts (ej. 3.0): ").strip() or 0)
    slippage = float(input("Slippage en pts (ej. 0): ").strip() or 0)
    res = input("Resultado (W/BE/L): ").strip().upper()
    pnl = float(input("PnL neto en USD (ej. 1.50, 0, -0.75): ").strip())
    nota = input("Nota opcional: ").strip()

    with open(FILE, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow({
            "fecha": fecha,
            "sesion": sesion,
            "dir": direction,
            "sl_pts": sl_pts,
            "spread": spread,
            "slippage": slippage,
            "res": res,
            "pnl": pnl,
            "nota": nota,
        })
    print("\nTrade guardado.\n")

def calc_stats(trades):
    bal = peak = INITIAL_BALANCE
    max_dd = 0.0
    gp = gl = 0.0
    w = be = l = 0

    for t in trades:
        p = float(t["pnl"])
        bal += p
        peak = max(peak, bal)
        dd = ((peak - bal) / peak) * 100 if peak > 0 else 0
        max_dd = max(max_dd, dd)
        if p > 0:
            gp += p
        elif p < 0:
            gl += abs(p)

        r = t["res"].upper()
        if r == "W":
            w += 1
        elif r == "BE":
            be += 1
        elif r == "L":
            l += 1

    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    wr = (w / (w + l) * 100) if (w + l) > 0 else 0.0
    return bal, pf, max_dd, w, be, l, wr

def show_report():
    trades = load_trades()
    if not trades:
        print("\nAún no hay trades registrados.\n")
        return

    bal, pf, dd, w, be, l, wr = calc_stats(trades)
    avg_sp = sum(float(t["spread"]) for t in trades) / len(trades)
    avg_sl = sum(float(t["slippage"]) for t in trades) / len(trades)

    print("\n" + "=" * 46)
    print(f"RESUMEN DEMO US30 | {len(trades)} trades")
    print("=" * 46)
    print(f"Balance:       ${INITIAL_BALANCE:.2f} -> ${bal:.2f} ({bal - INITIAL_BALANCE:+.2f})")
    print(f"W / BE / L:    {w} / {be} / {l} | WR(sin BE): {wr:.1f}%")
    print(f"Profit Factor: {pf:.2f}")
    print(f"Max Drawdown:  {dd:.1f}%")
    print(f"Spread prom.:  {avg_sp:.2f} pts | Slippage prom.: {avg_sl:.2f} pts")

    for s in ["NY", "ASIA"]:
        sub = [t for t in trades if t["sesion"] == s]
        if sub:
            sb, spf, sdd, sw, sbe, sl, swr = calc_stats(sub)
            print(f"\n  [{s}] {len(sub)} trades | PnL: {sb - INITIAL_BALANCE:+.2f} | W:{sw} BE:{sbe} L:{sl} | PF:{spf:.2f} | DD:{sdd:.1f}%")
    print("=" * 46 + "\n")

def main():
    ensure_file()
    while True:
        print("1) Registrar trade")
        print("2) Ver resumen / PF / DD")
        print("3) Salir")
        op = input("Opción: ").strip()
        if op == "1":
            add_trade()
        elif op == "2":
            show_report()
        elif op == "3":
            break
        else:
            print("Opción inválida.\n")

if __name__ == "__main__":
    main()
