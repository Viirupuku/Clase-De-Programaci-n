import gc
import os
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
SYMBOLS = ["US500", "USTEC", "XAUUSD"]
YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
CHUNK = 500_000

for sym in SYMBOLS:
    for year in YEARS:
        in_csv = os.path.join(BASE_DIR, f"Exness_{sym}_Raw_Spread_{year}.csv")
        out_csv = os.path.join(BASE_DIR, f"{sym}_{year}_5m.csv")

        if os.path.exists(out_csv):
            print(f"[SKIP] {sym} {year}: ya existe")
            continue
        if not os.path.exists(in_csv):
            print(f"[NO ENCONTRADO] {in_csv}")
            continue

        print(f"\n=== {sym} {year} ({os.path.getsize(in_csv) / 1e9:.2f} GB) ===")
        parts = []
        total_rows = 0

        for i, chunk in enumerate(
            pd.read_csv(in_csv, usecols=["Timestamp", "Bid", "Ask"], chunksize=CHUNK),
            start=1,
        ):
            chunk["Timestamp"] = pd.to_datetime(chunk["Timestamp"], utc=True, errors="coerce")
            chunk = chunk.dropna(subset=["Timestamp", "Bid", "Ask"])
            chunk["Spread"] = chunk["Ask"] - chunk["Bid"]
            chunk = chunk.set_index("Timestamp")

            ohlc = chunk["Bid"].resample("5min").ohlc().dropna()
            ohlc["sp_sum"] = chunk["Spread"].resample("5min").sum().reindex(ohlc.index)
            ohlc["sp_cnt"] = chunk["Spread"].resample("5min").count().reindex(ohlc.index)
            parts.append(ohlc)

            total_rows += len(chunk)
            if i % 10 == 0:
                print(f"  Bloque {i} ({total_rows:,} ticks)")

        df = pd.concat(parts).sort_index()
        agg = df.groupby(level=0).agg(
            Open=("open", "first"),
            High=("high", "max"),
            Low=("low", "min"),
            Close=("close", "last"),
            sp_sum=("sp_sum", "sum"),
            Ticks=("sp_cnt", "sum"),
        )
        agg["Spread"] = (agg["sp_sum"] / agg["Ticks"]).round(4)
        agg = agg[["Open", "High", "Low", "Close", "Spread", "Ticks"]]
        agg.index = agg.index.tz_convert("America/New_York")
        agg.index.name = "Timestamp"
        agg.to_csv(out_csv)

        print(f"  Listo {sym} {year}: {len(agg):,} velas | {agg.index[0]} -> {agg.index[-1]}")
        del parts, df, agg
        gc.collect()

print("\nConversión finalizada.")
