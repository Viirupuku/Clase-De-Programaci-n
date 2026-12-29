# Catálogo de Estrategias y Simuladores (`~/proyectos`)

Actualizado al 26 de diciembre de 2026. Este índice separa lo que está aprobado para prueba en vivo de lo que sigue en simulación, barrido o referencia histórica.

| Línea / Estrategia | Scripts / Archivos clave | Estado real | Siguiente paso |
| :--- | :--- | :--- | :--- |
| **ATR_CVD + EMA 100 (5m)** — `XAUUSDc` (Exness Cent) | `REGLAS_ATR_CVD_EMA100.md`, `bitacora_cent.py`, `calc_lote_xauusdc.py`, `sim_exness_cent_spread.py`, `resim_rr_velas_5m.py`, `test_xau_sesiones.py`, `audit_atr_cvd.py`, `build_cache_5m.py`, `backtest_por_anio.py`, `backtest_ema100_por_anio.py` | **Aprobada para prueba en vivo** | Completar 30 trades reales (`07:00–12:00` NY/Colombia, `spread_r <= 0.10R`, `TP = 2.0R`) |
| **Lucid 25K (DLL / Turbo / Escalado)** — Cuentas de fondeo | `mc_lucid_25k_dll.py`, `mc_lucid_25k_turbo.py`, `sim_25k_live_payouts.py`, `sim_25k_live_scaled.py` | **Simulación / Monte Carlo** | Consolidar reglas de evaluación, topes diarios y validación en cuenta/simulador objetivo |
| **EMA / VWAP `09_12` y Riesgo Escalonado** | `filter_ema_vwap_09_12.py`, `mc_cap_09_12.py`, `mc_ema_09_12.py`, `mc_stepped_ema100_09_12.py`, `sim_daily_cap_09_12.py`, `sim_fondeo_09_12.py`, `sweep_ema_09_12.py`, `sim_rr_real.py`, `yearly_ema100.py` | **Auditoría / Barrido** | Cerrar criterios de selección y congelar versión si se promueve |
| **Exploraciones previas / no portadas** (cruces de EMAs 3/10/20/50/200, M1 `USTECm` + `RSI(14)`, `ORB` `US30`) | Fuera del repo actual / notas previas | **Referencia / Archivo** | No operar en real sin re-auditar costos, spread y muestra |

## Nota de control
- **Exclusión de CAD:** `01_superficie_csv.py`, `02_tuberia_relleno_csv.py`, `03_visor_corte_canal.py` y `auto_canal_32m_v2.py` pertenecen a topografía y no forman parte del portafolio de trading.
- **Regla de promoción:** Ninguna línea pasa a "definitiva" sin bitácora cerrada y verificación de `AvgR` y `MaxDD` frente al supuesto de costos.

## Hallazgos en `scripts_backtest/` (recuperados)
- **1H Pullback / VWAP (`US30` y multiactivo):** `bt_pullback_htf_us30.py`, `bt_vwap_test_1h_us30.py`, `barrido_pullback_1h_us30.py`, `bt_multi_asset_1h.py`, `bt_cartera_us30_vwap_xau.py`, `test_vwap.py`, `test_turbo_vwap.py`
- **Estructura / Tendencia / Micro:** `test_fvg_1h_15m_ustec.py`, `backtest_cent_100usd.py`, `backtest_crt_fvg.py`, `backtest_pullback_ema_rsi.py`, `backtest_trend_15m.py`, `backtest_us30_orb.py`

## SESGO_159_NY (Validada — Auditoria 2020-2026)

* **Estado:** Aceptada / Validada (`audit_159.py`, sin `SL_fallback`)
* **Scripts:** `~/proyectos/backtest_159_solo.py` | `~/proyectos/audit_159.py`
* **Reloj y datos:** Velas `5m` en `America/New_York` (DST automático), remuestreadas a `1h`
* **Reglas de sesgo (`01:00` / `05:00`):**
  * **LONG:** `Close_05 > High_01` o (`Low_05 < Low_01` y `Close_05 > Low_01`) | Ancla: `min(Low_01, Low_05)`
  * **SHORT:** `Close_05 < Low_01` o (`High_05 > High_01` y `Close_05 < High_01`) | Ancla: `max(High_01, High_05)`
* **Ventanas (`5m`):** `07:00-09:00` (sesgo) y `09:00-12:00` si `Close_09 >= Low_05` (LONG) o `Close_09 <= High_05` (SHORT). Máx. 2 trades/día, sin solape
* **Gestión:** `TP_R = 2.0`, `SL` protegido + medio spread, cierre al final de ventana si no toca `SL`/`TP`
* **Prioridad:** 1. `USTEC` (`Lucid 25K`, revisar cobertura 2025: 106 trades) | 2. `US30` | 3. `XAUUSD` (`Exness Cent`, bitácora separada) | 4. `US500`
* **Correlación:** Fraccionar `R` si coinciden índices en la misma ventana NY
* **Bitácora (`bitacora_cent.py`):** Etiqueta `estrategia=SESGO_159_NY`, `cuenta=EXNESS_CENT|LUCID_25K`, `ventana=07-09|09-12`
* **Descartados (NO usar):** `SNR` aislado (`5m`), `CRT 1h` y barrido combinado `SNR+CRT+1/5/9` (directo e invertido)

## SESGO_159_ASIA (Variante secundaria — Auditoria 2020-2026)

* **Estado:** Secundaria / Complementaria (`audit_159_asia.py`, sin `SL_fallback`)
* **Scripts:** `~/proyectos/audit_159_asia.py` | Exploratorio: `~/proyectos/test_sesiones_159.py`
* **Reloj y anclas:** `America/New_York`, velas `19:00` (dia previo) y `23:00`, filtro `03:00`, ventanas `5m` `01:00-03:00` y `03:00-06:00` (`TP_R = 2.0`, max. 2 trades/sesion, sin solape)
* **Activos aprobados:** `USTEC` (`+0.049R` 1x / `+0.030R` 3x, `MaxDD -12.55R`, revisar 2025: 86 trades) y `US30` (`+0.044R` 1x / `+0.030R` 3x, `MaxDD -13.35R`)
* **Restricciones:** `XAUUSD` queda plano a `3x` spread (`-0.000R`, `MaxDD -27.01R`) y `US500` pasa a negativo (`-0.011R` 3x, anos negativos 2021 y 2026); no priorizar en sesgo asiatico
* **Bitacora:** Etiqueta separada `estrategia=SESGO_159_ASIA`, fraccionar `R` respecto a `SESGO_159_NY`

## XUUSCH:930 RR-1:3
- **Tipo:** ORB `09:30–09:35 America/New_York` (`close_break`, `m2=False`), RR **1:3**.
- **Documentación:** `REGLAS_XUUSCH_930_RR_1_3.md`
- **Resumen 2020–2026 (`Spread` real):**
  - `USTEC`: `+1415.00 R` | DD `12.62 R` | Ratio `112.1` | WR `48.8%` (`n=1577`)
  - `US30`: `+1401.92 R` | DD `10.49 R` | Ratio `133.6` | WR `47.5%` (`n=1621`)
  - `XAUUSD`: `+993.37 R` | DD `21.50 R` | Ratio `46.2` | WR `41.0%` (`n=1675`)
