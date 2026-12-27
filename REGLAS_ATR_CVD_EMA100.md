# Estrategia ATR_CVD + EMA 100 (5m) — XAUUSDc (Exness Cent)

- **Estado:** Aprobada para validación en vivo (30 trades reales)
- **Activo:** `XAUUSDc` (Cuenta Exness Cent, base `$100.00 USD` / `10,000 USC`)
- **Temporalidad:** `5m`
- **Ventana operativa:** `07:00–12:00` NY (`07:00–12:00` Colombia en horario estándar)
  - `Londres_Pre`: `07:00–09:00` NY / Colombia
  - `NY_AM`: `09:00–12:00` NY / Colombia
  - `NY_PM`: `12:00–17:00` NY / Colombia (secundaria/opcional, muestra baja)
- **Dirección (EMA 100 en 5m):**
  - `LONG`: cierre (`Close`) `>= EMA 100`
  - `SHORT`: cierre (`Close`) `< EMA 100`
- **Confirmación:** Señal `ATR_CVD` alineada con la dirección (expansión de `ATR(14)` + presión `CVD` a favor en compra; `CVD` negativo y confirmación bajista en venta).
- **Gestión de riesgo:**
  - `1R = 2.0%` (`$2.00 USD` / `200 USC` fijos por operación)
  - `SL` estructural: `1.5 × ATR(14)` en `5m`
  - `TP` base: **`2.0R`** (`2.5R` solo variante opcional en `Londres_Pre`)
  - Lote calculado con `calc_lote_xauusdc.py` (paso `0.01`)
- **Filtro de ejecución (Spread):**
  - Óptimo: `spread_r <= 0.10R`
  - No operar: `spread_r > 0.15R`
- **Registro y auditoría:** Cada trade debe registrarse en `bitacora_cent.py` (`~/proyectos/bitacora_xauusdc_30.csv`).

## Referencia histórica (5m, 2020–2026, Spread = 0.10R, TP = 2.0R)
- `Londres_Pre`: `n = 508` | `WR = 56.3%` | `SumR = +302.20R` | `AvgR = +0.595R` | `DD = -11.60R`
- `NY_AM`: `n = 618` | `WR = 46.9%` | `SumR = +263.20R` | `AvgR = +0.426R` | `DD = -8.80R`
- `Total XAUUSD` (incluye `NY_PM` con `n = 25`): `n = 1,151` | `WR = 51.3%` | `SumR = +581.90R` | `AvgR = +0.506R` | `DD = -8.90R`
