import argparse
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TZ_NY = ZoneInfo("America/New_York")
BASE_DIR = Path.home() / "proyectos"
CSV_PATH = BASE_DIR / "bitacora_trades.csv"

FIELDNAMES = [
    "timestamp_ny",
    "fecha_ny",
    "cuenta",
    "estrategia",
    "activo",
    "ventana",
    "lado",
    "r_riesgo_usd",
    "resultado_r",
    "pnl_usd",
    "spread_real",
    "notas",
]

VALID_CUENTAS = {"EXNESS_CENT", "LUCID_25K"}
VALID_ESTRATEGIAS = {"SESGO_159_NY", "SESGO_159_ASIA"}
VALID_LADOS = {"LONG", "SHORT"}
MAX_TRADES_DIA_CUENTA = 2


def ensure_csv():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()


def load_rows():
    ensure_csv()
    with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def warn_rules(cuenta, estrategia, activo, fecha_ny, rows):
    mismo_dia = [
        r for r in rows
        if r["cuenta"] == cuenta and r["fecha_ny"] == fecha_ny
    ]
    if len(mismo_dia) >= MAX_TRADES_DIA_CUENTA:
        print(
            f"[AVISO] Ya tienes {len(mismo_dia)} trades en {cuenta} el {fecha_ny} "
            f"(tope recomendado: {MAX_TRADES_DIA_CUENTA}/dia)."
        )
    if estrategia == "SESGO_159_ASIA" and activo in {"XAUUSD", "US500"}:
        print(
            f"[AVISO] {activo} en SESGO_159_ASIA no paso 3x spread en auditoria; "
            "usa fraccion minima o evita."
        )
    if cuenta == "EXNESS_CENT" and activo != "XAUUSD":
        print(
            f"[AVISO] En EXNESS_CENT la bitacora prioriza XAUUSD; revisa si {activo} "
            "corresponde a LUCID_25K."
        )


def cmd_add(args):
    cuenta = args.cuenta.upper()
    estrategia = args.estrategia.upper()
    activo = args.activo.upper()
    lado = args.lado.upper()

    if cuenta not in VALID_CUENTAS:
        raise SystemExit(f"Cuenta invalida: {cuenta}. Usa {sorted(VALID_CUENTAS)}")
    if estrategia not in VALID_ESTRATEGIAS:
        raise SystemExit(f"Estrategia invalida: {estrategia}. Usa {sorted(VALID_ESTRATEGIAS)}")
    if lado not in VALID_LADOS:
        raise SystemExit(f"Lado invalido: {lado}. Usa LONG o SHORT")

    now_ny = datetime.now(TZ_NY)
    fecha_ny = args.fecha or now_ny.strftime("%Y-%m-%d")
    ts_ny = args.ts or now_ny.strftime("%Y-%m-%d %H:%M:%S %Z")

    rows = load_rows()
    warn_rules(cuenta, estrategia, activo, fecha_ny, rows)

    r_usd = float(args.r_usd)
    res_r = float(args.resultado_r)
    pnl_usd = round(r_usd * res_r, 4)

    new_row = {
        "timestamp_ny": ts_ny,
        "fecha_ny": fecha_ny,
        "cuenta": cuenta,
        "estrategia": estrategia,
        "activo": activo,
        "ventana": args.ventana,
        "lado": lado,
        "r_riesgo_usd": f"{r_usd:.2f}",
        "resultado_r": f"{res_r:+.2f}",
        "pnl_usd": f"{pnl_usd:+.2f}",
        "spread_real": "" if args.spread is None else f"{float(args.spread):.2f}",
        "notas": args.notas or "",
    }

    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerow(new_row)

    print(
        f"[OK] {fecha_ny} | {cuenta} | {estrategia} | {activo} | "
        f"{lado} | {res_r:+.2f}R ({pnl_usd:+.2f} USD)"
    )


def cmd_summary(args):
    rows = load_rows()
    if args.cuenta:
        rows = [r for r in rows if r["cuenta"] == args.cuenta.upper()]
    if not rows:
        print("Sin operaciones registradas todavia.")
        return

    grupos = {}
    for r in rows:
        key = (r["cuenta"], r["estrategia"], r["activo"])
        g = grupos.setdefault(key, {"n": 0, "wins": 0, "sum_r": 0.0, "pnl": 0.0})
        res_r = float(r["resultado_r"])
        pnl = float(r["pnl_usd"])
        g["n"] += 1
        g["wins"] += 1 if res_r > 0 else 0
        g["sum_r"] += res_r
        g["pnl"] += pnl

    print(f"Total trades: {len(rows)} | Archivo: {CSV_PATH}")
    for (cuenta, est, act), g in sorted(grupos.items()):
        wr = (g["wins"] / g["n"]) * 100
        exp_r = g["sum_r"] / g["n"]
        print(
            f"  {cuenta:11s} | {est:14s} | {act:6s} | "
            f"N={g['n']:3d} | Win%={wr:5.1f}% | Exp={exp_r:+.3f}R | "
            f"Total={g['sum_r']:+6.2f}R | PnL={g['pnl']:+7.2f} USD"
        )


def build_parser():
    p = argparse.ArgumentParser(description="Bitacora separada para Exness Cent y Lucid 25K.")
    sub = p.add_subparsers(dest="cmd", required=True)

    add_p = sub.add_parser("add", help="Registrar una operacion")
    add_p.add_argument("--cuenta", required=True, help="EXNESS_CENT o LUCID_25K")
    add_p.add_argument("--estrategia", required=True, help="SESGO_159_NY o SESGO_159_ASIA")
    add_p.add_argument("--activo", required=True, help="XAUUSD, USTEC, US30, US500")
    add_p.add_argument("--ventana", default="07-09", help="Ej: 07-09, 09-12, 01-03, 03-06")
    add_p.add_argument("--lado", required=True, help="LONG o SHORT")
    add_p.add_argument("--r-usd", required=True, help="Valor de 1R en USD (ej. 1.00 en Cent)")
    add_p.add_argument("--resultado-r", required=True, help="Resultado en R (ej. 2.0, -1.0, 0.4)")
    add_p.add_argument("--spread", default=None, help="Spread observado en vivo")
    add_p.add_argument("--fecha", default=None, help="YYYY-MM-DD (opcional)")
    add_p.add_argument("--ts", default=None, help="Timestamp NY opcional")
    add_p.add_argument("--notas", default="", help="Nota breve")
    add_p.set_defaults(func=cmd_add)

    sum_p = sub.add_parser("summary", help="Resumen por cuenta, estrategia y activo")
    sum_p.add_argument("--cuenta", default=None, help="Filtrar por EXNESS_CENT o LUCID_25K")
    sum_p.set_defaults(func=cmd_summary)

    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
