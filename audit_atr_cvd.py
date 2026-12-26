import argparse
from pathlib import Path
import pandas as pd


def find_csv() -> Path:
    for p in [
        Path.home() / "datos_backtest" / "operaciones_backtest_turbo.csv",
        Path("operaciones_backtest_turbo.csv"),
        Path.home() / "operaciones_backtest_turbo.csv",
        Path("/sdcard/Download/operaciones_backtest_turbo.csv"),
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontro operaciones_backtest_turbo.csv")


def metrics(s: pd.Series) -> tuple[float, float, int, int]:
    cum = s.cumsum()
    dd = float((cum - cum.cummax()).min())
    max_w = max_l = cur_w = cur_l = 0
    for v in s:
        if v > 0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
    return float(s.sum()), dd, max_w, max_l


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h-start", type=int, default=9)
    ap.add_argument("--h-end", type=int, default=16)
    ap.add_argument("--sym", default=None)
    args = ap.parse_args()

    df = pd.read_csv(find_csv())
    df["op_ny"] = pd.to_datetime(df["op"], utc=True).dt.tz_convert("America/New_York")
    df["hour_ny"] = df["op_ny"].dt.hour

    atr = df[df["mod"] == "ATR_CVD"].copy()
    if args.sym:
        atr = atr[atr["sym"] == args.sym]

    tot, dd, mw, ml = metrics(atr["r"])
    wr = (atr["r"] > 0).mean() * 100
    print(f"BASE ATR_CVD ({args.sym or 'ALL'}): n={len(atr)} | R={tot:.2f} | WR={wr:.2f}% | DD={dd:.2f} | W={mw}/L={ml}")

    filt = atr[(atr["hour_ny"] >= args.h_start) & (atr["hour_ny"] < args.h_end)]
    ftot, fdd, fmw, fml = metrics(filt["r"])
    fwr = (filt["r"] > 0).mean() * 100
    print(f"FILTRO NY {args.h_start:02d}-{args.h_end:02d}: n={len(filt)} | R={ftot:.2f} | WR={fwr:.2f}% | DD={fdd:.2f} | W={fmw}/L={fml}")

    print("\nPor ano (filtrado):")
    for y, g in filt.groupby("year"):
        ytot, ydd, _, yml = metrics(g["r"])
        ywr = (g["r"] > 0).mean() * 100
        print(f"  {y}: n={len(g):3d} | R={ytot:+7.2f} | WR={ywr:5.2f}% | DD={ydd:6.2f} | L={yml:2d}")


if __name__ == "__main__":
    main()
