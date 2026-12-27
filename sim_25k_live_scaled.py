import numpy as np


def sim_live_scaled(
    r_early: float = 50.0,
    r_late: float = 75.0,
    buffer_keep: float = 250.0,
    sims: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    dll, max_loss, min_day, target_cycle = 600.0, 1000.0, 100.0, 500.0
    survived, sess_list, trades_list, payouts_list = 0, [], [], []

    for _ in range(sims):
        bal = peak = 0.0
        tot_t = tot_s = 0
        total_withdrawn = 0.0
        ok = True

        for cycle in range(1, 6):
            risk_usd = r_early if cycle <= 2 else r_late
            green = 0
            cyc_bal = 0.0
            steps = 0

            while green < 5 or cyc_bal < target_cycle:
                steps += 1
                if steps > 150:
                    ok = False
                    break
                day_pnl = 0.0
                for _ in range(3):
                    tot_t += 1
                    u = rng.random()
                    r = (rng.exponential(1.2) + 0.6) if u < 0.44 else -1.0
                    pnl = (r + 0.12) * risk_usd
                    if day_pnl + pnl < -dll:
                        pnl = -dll - day_pnl
                    day_pnl += pnl
                    bal += pnl
                    cyc_bal += pnl
                    if bal > peak:
                        peak = bal
                    if bal <= peak - max_loss:
                        ok = False
                        break
                    if day_pnl <= -dll:
                        break
                tot_s += 1
                if not ok:
                    break
                if day_pnl >= min_day:
                    green += 1

            if not ok:
                break

            # Tras el ciclo 1-2 se deja un colchon opcional antes de retirar el resto
            if cycle <= 2 and bal > buffer_keep:
                w = max(0.0, bal - buffer_keep)
                total_withdrawn += w
                bal = buffer_keep
            else:
                w = max(0.0, cyc_bal)
                total_withdrawn += w
                bal = max(0.0, bal - w)
            peak = bal

        if ok:
            survived += 1
            sess_list.append(tot_s)
            trades_list.append(tot_t)
            payouts_list.append(total_withdrawn)

    return {
        "surv_pct": survived / sims * 100.0,
        "med_days": float(np.median(sess_list)) if sess_list else float("nan"),
        "med_trades": float(np.median(trades_list)) if trades_list else float("nan"),
        "med_withdrawn": float(np.median(payouts_list)) if payouts_list else float("nan"),
    }


if __name__ == "__main__":
    scenarios = [
        ("Fijo $50 (retiro 100%)", 50.0, 50.0, 0.0),
        ("$50 -> $75 sin colchon", 50.0, 75.0, 0.0),
        ("$50 -> $75 (colchon $250)", 50.0, 75.0, 250.0),
        ("$50 -> $75 (colchon $500)", 50.0, 75.0, 500.0),
    ]
    for label, r1, r2, buf in scenarios:
        st = sim_live_scaled(r1, r2, buf)
        print(
            f"{label:26s} | Surv={st['surv_pct']:5.1f}% | "
            f"MedDays={st['med_days']:5.1f} (~{st['med_days']/21:.1f} mo) | "
            f"RetiroMed=${st['med_withdrawn']:7.0f}"
        )
