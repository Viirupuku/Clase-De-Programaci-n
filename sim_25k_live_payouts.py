import numpy as np


def sim_live(risk_usd: float, sims: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    dll, max_loss, min_day, target_cycle = 600.0, 1000.0, 100.0, 500.0
    survived, sess_list, trades_list = 0, [], []

    for _ in range(sims):
        bal = peak = 0.0
        tot_t = tot_s = 0
        ok = True
        for _ in range(5):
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
        if ok:
            survived += 1
            sess_list.append(tot_s)
            trades_list.append(tot_t)

    return {
        "surv_pct": survived / sims * 100.0,
        "med_days": float(np.median(sess_list)) if sess_list else float("nan"),
        "med_trades": float(np.median(trades_list)) if trades_list else float("nan"),
    }


if __name__ == "__main__":
    for r in (40, 50, 75, 100):
        st = sim_live(float(r))
        print(
            f"1R=${r:3d} | Surv={st['surv_pct']:5.1f}% | "
            f"MedDays={st['med_days']:5.1f} (~{st['med_days']/21:.1f} mo) | MedTrades={st['med_trades']:5.1f}"
        )
