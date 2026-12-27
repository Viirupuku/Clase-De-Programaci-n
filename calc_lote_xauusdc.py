def calcular_lote_cent(
    balance_usd: float = 100.0,
    riesgo_pct: float = 2.0,
    sl_dolares: float = 3.50,
    spread_dolares: float = 0.30,
) -> None:
    riesgo_usd = balance_usd * (riesgo_pct / 100.0)
    riesgo_usc = riesgo_usd * 100.0

    # En XAUUSDc (contrato tipico 1 oz): 1.00 lote gana/pierde $1.00 por cada $1.00 que se mueva el oro
    lote = riesgo_usd / sl_dolares
    costo_spread_r = spread_dolares / sl_dolares

    print(f"=== EXNESS CENT XAUUSDc ===")
    print(f"Balance: ${balance_usd:.2f} USD ({balance_usd*100:.0f} USC)")
    print(f"Riesgo (1R = {riesgo_pct:.1f}%): ${riesgo_usd:.2f} USD ({riesgo_usc:.0f} USC)")
    print(f"SL distancia: ${sl_dolares:.2f} | Spread: ${spread_dolares:.2f}")
    print(f"Lote sugerido: {lote:.2f} lotes Cent (redondear a paso 0.01)")
    print(f"Impacto del spread: {costo_spread_r:.2f}R")

    if costo_spread_r <= 0.10:
        print("Estado: OK (spread <= 0.10R, zona rentable)")
    elif costo_spread_r <= 0.15:
        print("Estado: PRECAUCION (spread 0.10R-0.15R, margen justo)")
    else:
        print("Estado: NO ENTRAR (spread > 0.15R, erosiona tu ventaja)")


if __name__ == "__main__":
    sl = float(input("Distancia SL en dolares de oro (ej. 3.50): "))
    sp = float(input("Spread actual en dolares de oro (ej. 0.30): "))
    calcular_lote_cent(balance_usd=100.0, riesgo_pct=2.0, sl_dolares=sl, spread_dolares=sp)
