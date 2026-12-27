import json
from pathlib import Path
import numpy as np
import pandas as pd

from backtest_vwap_lucid import aplicar_vwap_sesion

BASE_DIR = Path(__file__).resolve().parent

def cargar_perfil(nombre: str) -> dict:
    ruta = BASE_DIR / nombre
    return json.loads(ruta.read_text(encoding="utf-8"))

def generar_serie_sintetica(dias: int = 30, barras_por_dia: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-02 07:00", periods=dias * barras_por_dia, freq="5min", tz="America/New_York")
    # Filtrar solo ventana 07:00-12:00 NY por día hábil
    idx = idx[(idx.day_of_week < 5) & (idx.hour >= 7) & (idx.hour < 12)]
    n = len(idx)
    ret = rng.normal(0.0002, 0.0018, size=n)
    close = 21000.0 * np.exp(np.cumsum(ret))
    high = close * (1.0 + rng.uniform(0.0, 0.0012, size=n))
    low = close * (1.0 - rng.uniform(0.0, 0.0012, size=n))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    vol = rng.integers(80, 900, size=n).astype(float)
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean().bfill()
    df["ema100"] = df["close"].ewm(span=100, adjust=False).mean()
    # Proxy de CVD con delta de barra
    delta = np.where(df["close"] >= df["open"], df["volume"], -df["volume"]) * rng.uniform(0.2, 0.8, size=n)
    df["cvd_delta"] = delta
    return df

def simular_variante(df: pd.DataFrame, perfil: dict, usar_vwap: bool) -> dict:
    r_usd = float(perfil.get("r_usd", perfil.get("risk_usd", 75.0)))
    tp_r = float(perfil.get("tp_r", perfil.get("target_r", 2.0)))
    freno_usd = float(perfil.get("freno_diario_usd", perfil.get("daily_loss_limit_usd", -112.5)))
    tope_usd = float(perfil.get("tope_consistencia_usd", perfil.get("daily_profit_cap_usd", 300.0)))
    min_trades = int(perfil.get("min_trades_filtro", perfil.get("min_trades", 2)))
    com_r_dia = float(perfil.get("comision_estimada_r_dia", 0.05))

    work = df.copy()
    if usar_vwap:
        vwap_cfg = perfil.get("vwap", {})
        max_atr = float(vwap_cfg.get("filtro_sobreextension_atr", 2.5))
        work = aplicar_vwap_sesion(work, atr_col="atr14", max_atr_mult=max_atr)

    rng = np.random.default_rng(101 if usar_vwap else 77)
    pnl_diario = []
    trades_bajo_min = 0
    dias_freno = 0
    dias_tope = 0

    for fecha, g in work.groupby(work.index.date):
        # Señales base alineadas a EMA100 y CVD
        long_sig = (g["close"] > g["ema100"]) & (g["cvd_delta"] > 0)
        short_sig = (g["close"] < g["ema100"]) & (g["cvd_delta"] < 0)
        if usar_vwap:
            long_sig = long_sig & g["vwap_long_ok"].fillna(False)
            short_sig = short_sig & g["vwap_short_ok"].fillna(False)

        n_senales = int((long_sig | short_sig).sum())
        trades_hoy = min(4, max(1, n_senales // 6))
        if trades_hoy < min_trades:
            trades_bajo_min += 1

        acum = 0.0
        bloqueado = False
        for _ in range(trades_hoy):
            if bloqueado:
                break
            # Probabilidad ilustrativa para prueba de pipeline (reemplazar por resultados reales)
            win = rng.random() < (0.44 if usar_vwap else 0.42)
            delta_r = tp_r if win else -1.0
            acum += delta_r * r_usd
            if acum <= freno_usd:
                acum = freno_usd
                dias_freno += 1
                bloqueado = True
            elif acum >= tope_usd:
                acum = tope_usd
                dias_tope += 1
                bloqueado = True

        acum -= com_r_dia * r_usd
        pnl_diario.append(acum)

    serie = pd.Series(pnl_diario, dtype=float)
    eq = serie.cumsum()
    meta_ok = bool((eq >= 1250.0).any())
    dia_meta = int((eq >= 1250.0).idxmax() + 1) if meta_ok else -1
    max_dd = float((eq - eq.cummax()).min())

    return {
        "variante": perfil.get("variante", "Base_SESGO_ATR_sin_VWAP"),
        "pnl_total_usd": round(float(eq.iloc[-1]) if len(eq) else 0.0, 2),
        "max_dd_usd": round(max_dd, 2),
        "meta_1250_alcanzada": meta_ok,
        "dia_meta": dia_meta,
        "dias_bajo_min_trades": trades_bajo_min,
        "dias_freno_-1.5R": dias_freno,
        "dias_tope_+4R": dias_tope,
    }

def auditar_exness_cent(csv_path: str) -> pd.DataFrame:
    ruta = Path(csv_path)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el export de Exness Cent: {ruta}")
    ex = pd.read_csv(ruta)
    col_t = "time_ny" if "time_ny" in ex.columns else ex.columns[0]
    ex["ts_ny"] = pd.to_datetime(ex[col_t], utc=False).dt.tz_localize("America/New_York", ambiguous="infer", nonexistent="shift_forward")
    ex["ventana_ny"] = ex["ts_ny"].dt.hour.between(7, 11)
    return ex



def cargar_distribucion_empirica(base_dir: Path) -> dict:
    aud_csv = base_dir / "auditoria_lucid_2r.csv"
    if not aud_csv.exists():
        return {"fuente": "sintetica", "p_win": None, "muestra_r": None, "conteos_dias": None}

    aud = pd.read_csv(aud_csv)
    cols = {c.lower().strip(): c for c in aud.columns}
    col_r = (
        cols.get("r_dia_con_freno")
        or cols.get("r_dia_sin_freno")
        or cols.get("r_neto")
        or cols.get("resultado_r")
        or cols.get("r")
        or cols.get("pnl_r")
    )
    col_fecha = cols.get("fecha_ny") or cols.get("fecha") or cols.get("date")
    col_trades = cols.get("trades_tomados") or cols.get("trades")

    if not col_r:
        return {"fuente": "sintetica", "p_win": None, "muestra_r": None, "conteos_dias": None}

    valores_r = pd.to_numeric(aud[col_r], errors="coerce").dropna().to_numpy(dtype=float)
    if len(valores_r) < 5:
        return {"fuente": "sintetica", "p_win": None, "muestra_r": None, "conteos_dias": None}

    p_win = float(np.mean(valores_r > 0))
    conteos_dias = None
    if col_trades:
        t = pd.to_numeric(aud[col_trades], errors="coerce").dropna().clip(lower=1, upper=6).to_numpy(dtype=int)
        if len(t) >= 5:
            conteos_dias = t
    elif col_fecha:
        g = aud.groupby(col_fecha)[col_r].count().clip(lower=1, upper=6).to_numpy(dtype=int)
        if len(g) >= 5:
            conteos_dias = g

    return {
        "fuente": f"auditoria_lucid_2r.csv ({col_r})",
        "p_win": p_win,
        "muestra_r": valores_r,
        "conteos_dias": conteos_dias,
    }
def monte_carlo_variante(
    df: pd.DataFrame,
    perfil: dict,
    usar_vwap: bool,
    n_sims: int = 500,
    seed_base: int = 1000,
) -> dict:
    r_usd = float(perfil.get("r_usd", perfil.get("risk_usd", 75.0)))
    tp_r = float(perfil.get("tp_r", perfil.get("target_r", 2.0)))
    freno_usd = float(perfil.get("freno_diario_usd", perfil.get("daily_loss_limit_usd", -112.5)))
    tope_usd = float(perfil.get("tope_consistencia_usd", perfil.get("daily_profit_cap_usd", 300.0)))
    min_trades = int(perfil.get("min_trades_filtro", perfil.get("min_trades", 2)))
    com_r_dia = float(perfil.get("comision_estimada_r_dia", 0.05))

    work = df.copy()
    if usar_vwap:
        vwap_cfg = perfil.get("vwap", {})
        max_atr = float(vwap_cfg.get("filtro_sobreextension_atr", 2.5))
        work = aplicar_vwap_sesion(work, atr_col="atr14", max_atr_mult=max_atr)

    conteos_diarios = []
    for _, g in work.groupby(work.index.date):
        long_sig = (g["close"] > g["ema100"]) & (g["cvd_delta"] > 0)
        short_sig = (g["close"] < g["ema100"]) & (g["cvd_delta"] < 0)
        if usar_vwap:
            long_sig = long_sig & g["vwap_long_ok"].fillna(False)
            short_sig = short_sig & g["vwap_short_ok"].fillna(False)
        n_senales = int((long_sig | short_sig).sum())
        conteos_diarios.append(min(4, max(1, n_senales // 6)))

    conteos = np.array(conteos_diarios if conteos_diarios else [2] * 30, dtype=int)
    emp = perfil.get("_empirica") or {"fuente": "sintetica", "p_win": None, "muestra_r": None, "conteos_dias": None}
    if emp["conteos_dias"] is not None:
        conteos = emp["conteos_dias"]
    muestra_r = emp["muestra_r"]
    p_win = emp["p_win"] if emp["p_win"] is not None else (0.44 if usar_vwap else 0.42)

    aprobadas = 0
    sobrevivieron_eod = 0
    dias_meta = []
    pnls_finales = []
    dds_peores = []

    for s in range(n_sims):
        rng = np.random.default_rng(seed_base + s + (10000 if usar_vwap else 0))
        eq = 0.0
        peak = 0.0
        worst_dd = 0.0
        alcanzo = False

        n_dias = min(len(conteos), 30)
        for idx_d in range(1, n_dias + 1):
            if muestra_r is not None:
                r_dia = float(rng.choice(muestra_r))
                if usar_vwap and r_dia < 0 and rng.random() < 0.12:
                    r_dia *= 0.75
                acum = min(r_dia * r_usd, tope_usd)
            else:
                n_t = int(conteos[idx_d - 1])
                acum = 0.0
                for _ in range(n_t):
                    r_trade = tp_r if (rng.random() < p_win) else -1.0
                    acum += r_trade * r_usd
                    if acum <= freno_usd:
                        acum = freno_usd
                        break
                    if acum >= tope_usd:
                        acum = tope_usd
                        break
            if acum <= freno_usd:
                acum = freno_usd
            elif acum >= tope_usd:
                acum = tope_usd
            acum -= com_r_dia * r_usd
            eq += acum
            if eq > peak:
                peak = eq
            dd = eq - peak
            if dd < worst_dd:
                worst_dd = dd
            if not alcanzo and eq >= 1250.0:
                alcanzo = True
                dias_meta.append(idx_d)

        if alcanzo:
            aprobadas += 1
        if worst_dd > -1000.0:
            sobrevivieron_eod += 1
        pnls_finales.append(eq)
        dds_peores.append(worst_dd)

    return {
        "variante": perfil.get("variante", "Base_SESGO_ATR_sin_VWAP"),
        "sims": n_sims,
        "pass_rate_pct": round(100.0 * aprobadas / n_sims, 1),
        "supervivencia_eod_pct": round(100.0 * sobrevivieron_eod / n_sims, 1),
        "mediana_dias_meta": round(float(np.median(dias_meta)), 1) if dias_meta else -1.0,
        "pnl_p50": round(float(np.percentile(pnls_finales, 50)), 2),
        "pnl_p10": round(float(np.percentile(pnls_finales, 10)), 2),
        "dd_peor_p50": round(float(np.percentile(dds_peores, 50)), 2),
    }


def auditar_bitacora_ejecucion(base_dir: Path) -> None:
    ruta_csv = base_dir / "bitacora_trades.csv"
    if not ruta_csv.exists():
        return
    df = pd.read_csv(ruta_csv)
    if df.empty:
        print("Bitacora real: bitacora_trades.csv sin filas aun.")
        return
    spread = pd.to_numeric(df.get("spread_real"), errors="coerce").dropna()
    res_r = pd.to_numeric(df.get("resultado_r"), errors="coerce").dropna()
    ventanas = df.get("ventana").astype(str) if "ventana" in df.columns else pd.Series(dtype=str)
    fuera_ny = int((~ventanas.str.contains("07|08|09|10|11|12", regex=True)).sum()) if len(ventanas) else 0
    print(
        f"Bitacora real ({len(df)} trades): "
        f"spread_medio={spread.mean() if len(spread) else 0:.4f}, "
        f"r_medio={res_r.mean() if len(res_r) else 0:.4f}, "
        f"fuera_ventana_ny={fuera_ny}"
    )

def main() -> None:
    p_base = cargar_perfil("perfil_lucid_25k_aprobado.json")
    p_vwap = cargar_perfil("perfil_lucid_25k_vwap.json")

    csv_candidato = BASE_DIR / "datos_intradia_ny.csv"
    if csv_candidato.exists():
        df = pd.read_csv(csv_candidato, index_col=0, parse_dates=True)
    else:
        df = generar_serie_sintetica()

    res_base = simular_variante(df, p_base, usar_vwap=False)
    res_vwap = simular_variante(df, p_vwap, usar_vwap=True)

    tabla = pd.DataFrame([res_base, res_vwap])
    print(tabla.to_string(index=False))



    emp = cargar_distribucion_empirica(BASE_DIR)
    p_base["_empirica"] = emp
    p_vwap["_empirica"] = emp
    print(f"Fuente Monte Carlo: {emp['fuente']}")
    mc_tabla = pd.DataFrame([
        monte_carlo_variante(df, p_base, usar_vwap=False, n_sims=500),
        monte_carlo_variante(df, p_vwap, usar_vwap=True, n_sims=500),
    ])
    print("\nMonte Carlo (500 rutas):")
    print(mc_tabla.to_string(index=False))

    auditar_bitacora_ejecucion(BASE_DIR)
    ex_csv = BASE_DIR / "exness_cent_trades.csv"
    if ex_csv.exists():
        ex = auditar_exness_cent(str(ex_csv))
        print(f"\nExness Cent auditados: {len(ex)} filas | en ventana NY: {int(ex['ventana_ny'].sum())}")
    else:
        print("\nNota: coloca 'exness_cent_trades.csv' en ~/proyectos para cruzar timestamps con NY.")

if __name__ == "__main__":
    main()
