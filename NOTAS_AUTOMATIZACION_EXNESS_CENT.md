# Automatización ATR_CVD + EMA 100 (XAUUSDc / Exness Cent)

- **Prerrequisito:** 30 trades manuales cerrados en `bitacora_cent.py`
- **Separación:** lógica de auditoría en `~/proyectos`; ejecución ligera en EA/cBot con `trade_id`
- **Guardrails:** `spread_r <= 0.10R` (bloqueo `> 0.15R`), `1R = 2%` (`200 USC` sobre `$100`), `SL = 1.5 * ATR(14)`, `TP = 2.0R`, ventana `07:00–12:00` NY/Colombia
- **Kill-switch:** pausa automática por desconexión, spread anómalo o rechazo de órdenes
