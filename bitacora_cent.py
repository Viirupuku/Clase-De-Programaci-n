import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

LOG_PATH = Path.home() / "proyectos" / "bitacora_xauusdc_30.csv"
TZ_NY = ZoneInfo("America/New_York")

FIELDS = [
    "timestamp_ny",
    "sesion",
    "lado",
    "sl_usd",
    "spread_usd",
    "spread_r",
    "lote_cent",
    "tp_r",
    "resultado_r",
    "resultado_usd",
    "nota",
]


def clasificar_sesion(dt_ny: datetime) -> str:
    h = dt_ny.hour
    if 7 <= h < 9:
        return "Londres_Pre"
    if 9 <= h < 12:
        return "NY_AM"
    if 12 <= h < 17:
        return "NY_PM"
    return "Fuera_Ventana"


def registrar_trade() -> None:
    now_ny = datetime.now(TZ_NY)
    sesion_def = clasificar_sesion(now_ny)

    print(f"Hora NY actual: {now_ny.strftime('%Y-%m-%d %H:%M')} | Sesion detectada: {sesion_def}")
    sesion = input(f"Sesion [{sesion_def}]: ").strip() or sesion_def
    lado = (input("Lado (LONG/SHORT): ").strip().upper() or "LONG")
    sl_usd = float(input("SL distancia en USD (ej. 3.50): "))
    spread_usd = float(input("Spread actual en USD (ej. 0.30): "))
    lote_cent = float(input("Lote Cent ejecutado (ej. 0.57): "))
    tp_r = float(input("TP objetivo en R [2.0]: ") or "2.0")
    resultado_r = float(input("Resultado neto en R (ej. 2.0, -1.0, 0.0): "))
    nota = input("Nota breve (opcional): ").strip()

    riesgo_usd = 2.0  # 1R = 2% de $100 USD
    spread_r = spread_usd / sl_usd if sl_usd else 0.0
    resultado_usd = resultado_r * riesgo_usd

    existe = LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not existe:
            w.writeheader()
        w.writerow({
            "timestamp_ny": now_ny.strftime("%Y-%m-%d %H:%M:%S"),
            "sesion": sesion,
            "lado": lado,
            "sl_usd": f"{sl_usd:.2f}",
            "spread_usd": f"{spread_usd:.2f}",
            "spread_r": f"{spread_r:.3f}",
            "lote_cent": f"{lote_cent:.2f}",
            "tp_r": f"{tp_r:.1f}",
            "resultado_r": f"{resultado_r:+.2f}",
            "resultado_usd": f"{resultado_usd:+.2f}",
            "nota": nota,
        })
    print(f"Guardado en {LOG_PATH}")


def resumir() -> None:
    if not LOG_PATH.exists():
        print("Aun no hay operaciones registradas.")
        return

    with LOG_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    n = len(rows)
    rs = [float(r["resultado_r"]) for r in rows]
    usds = [float(r["resultado_usd"]) for r in rows]
    sprs = [float(r["spread_r"]) for r in rows]

    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for val in rs:
        eq += val
        peak = max(peak, eq)
        max_dd = min(max_dd, eq - peak)

    wins = sum(1 for x in rs if x > 0)
    print(f"\n=== RESUMEN BITACORA ({n}/30 trades) ===")
    print(f"Win%: {wins/n*100:.1f}% | SumR: {sum(rs):+.2f}R | AvgR: {sum(rs)/n:+.3f}R")
    print(f"PNL USD: {sum(usds):+.2f} | MaxDD: {max_dd:+.2f}R | SpreadR prom: {sum(sprs)/n:.3f}R")

    por_sesion: dict[str, list[float]] = {}
    for r in rows:
        por_sesion.setdefault(r["sesion"], []).append(float(r["resultado_r"]))

    for s, vals in sorted(por_sesion.items()):
        w = sum(1 for x in vals if x > 0)
        print(f"  {s:<12s} | n={len(vals):2d} | WR={w/len(vals)*100:5.1f}% | SumR={sum(vals):+6.2f} | AvgR={sum(vals)/len(vals):+.3f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "resumen":
        resumir()
    else:
        registrar_trade()
        resumir()
