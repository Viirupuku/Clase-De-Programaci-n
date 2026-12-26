import json
import numpy as np
import pandas as pd
import backtest_rsi_1m_ny_asia as base

if __name__ == "__main__":
    raw, source = base.load_local_csv(base.CONFIG["csv_candidates"])
    if raw is None:
        ref = base.fetch_yahoo_1m_ref(base.CONFIG["symbol"])
        raw = base.make_synthetic_month_ny_asia(
            base.CONFIG["month_sessions"], base.CONFIG["start_price"], ref_df=ref
        )
        source = "synthetic_1m_1mo_ref_yahoo5d" if ref is not None else "synthetic_1m_1mo"

    if "time" not in raw.columns:
        raw["time"] = pd.date_range("2026-11-23 00:00", periods=len(raw), freq="1min", tz="America/New_York")

    df = raw.copy()
    df["rsi"] = base.calc_rsi(df["close"], base.CONFIG["rsi_period"])
    df["atr"] = base.calc_atr(df, base.CONFIG["atr_period"])
    mins = df["time"].dt.hour.to_numpy() * 60 + df["time"].dt.minute.to_numpy()
    df["session"] = np.where((mins >= 570) & (mins < 960), "NY", np.where((mins >= 1140) | (mins < 180), "ASIA", "OTHER"))
    df = df.dropna().reset_index(drop=True)

    runs = []
    for sp in [2.0, 3.0, 4.0]:
        cfg = dict(base.CONFIG, spread_points=sp)
        tdf = base.backtest_session(df, "ASIA", cfg)
        row = {"spread_points": sp, "trades": int(len(tdf)), "win_rate_pct": None, "net_points": 0.0, "profit_factor": None, "max_drawdown_pts": 0.0}
        if not tdf.empty:
            pnl = tdf["net_points"]
            gw, gl = pnl[pnl > 0].sum(), abs(pnl[pnl < 0].sum())
            eq = pnl.cumsum()
            row.update({
                "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
                "net_points": round(float(pnl.sum()), 2),
                "profit_factor": round(float(gw / gl), 2) if gl > 0 else None,
                "max_drawdown_pts": round(float((eq.cummax() - eq).max()), 2),
            })
        runs.append(row)

    out = {"strategy": "rsi_30_70_1m_no_ema_no_be", "session": "ASIA", "source": source, "runs": runs}
    with open("stress_asia_1m.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
