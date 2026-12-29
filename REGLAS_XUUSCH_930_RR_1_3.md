# XUUSCH:930 RR-1:3

- **Lógica base:** ORB de apertura Nueva York (`09:30–09:35 America/New_York`), entrada por ruptura al cierre de vela de 5m (`close_break`, `m2=False`).
- **Diferencia vs. historial previo:** En el borrador/resumen del otro chat se mencionaba `09:00–09:30 NY` con Modelo 1 / Modelo 2; en esta versión validada queda fijada como `09:30–09:35 NY` con `close_break` (`m2=False`) tras descartar `intrabaro_break` (`m2=True`) por su mayor drawdown.
- **Gestión:** RR fijo **1:3**, máximo 2 stops por sesión (`max_stops=2`).
- **Parámetros probados (con `Spread` real):**
  - `USTEC`: `sl_pts=15.0`, `slip=0.5`
  - `US30`: `sl_pts=30.0`, `slip=1.0`
  - `XAUUSD`: `sl_pts=2.5`, `slip=0.1`

## Resultados backtest 2020–2026 (con `Spread` real)

| Activo | RR | n | wr% | net_R | dd_R | ratio (`net_R / dd_R`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| USTEC | 3.0 | 1577 | 48.8 | 1415.00 | 12.62 | 112.1 |
| US30 | 3.0 | 1621 | 47.5 | 1401.92 | 10.49 | 133.6 |
| XAUUSD | 3.0 | 1675 | 41.0 | 993.37 | 21.50 | 46.2 |

## Notas de cobertura y riesgo
- `USTEC_2025_5m.csv` truncado al `2025-07-20` (73 trades en `close_break`).
- `US30_2025_5m.csv` truncado al `2025-07-13`.
- `XAUUSD_2025_5m.csv` completo (69,939 velas).
- En `XAUUSD`, usar menor % de riesgo por operación debido a que su `dd_R` duplica al de los índices.

## Scripts asociados
- `run_sim_ustec.py`
- `test_rr_ustec.py`
- `test_spread_ustec.py`
- `test_us30_xauusd_spread.py`

## Auditoría de rachas — Portafolio USTEC + US30 (2020–2026)
- **SUMA (1.0 + 1.0):** racha máxima de 6 días rojos, peor racha `-13.66 R`, peor ventana de 5 días `-11.39 R`, peor día combinado `-2.33 R`.
- **50/50 (0.5 + 0.5):** racha máxima de 6 días rojos, peor racha `-6.83 R`, peor ventana de 5 días `-5.69 R`, `dd_R` `10.42 R`.
