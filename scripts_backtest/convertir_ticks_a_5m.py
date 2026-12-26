import os
import pandas as pd

IN_CSV = os.path.expanduser("~/proyectos/Exness_US30_Raw_Spread_2024.csv")
OUT_CSV = os.path.expanduser("~/proyectos/US30_2024_5m.csv")
CHUNK = 500_000

parts = []
total_rows = 0

print("Procesando ticks por bloques...")
for i, chunk in enumerate(
    pd.read_csv(
        IN_CSV,
        usecols=["Timestamp", "Bid", "Ask"],
        chunksize=CHUNK,
    ),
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
    print(f"  Bloque {i} listo ({total_rows:,} ticks)")

print("Uniendo velas de 5m...")
df = pd.concat(parts).sort_index()
agg = df.groupby(level=0).agg(
    Open=("open", "first"),
    High=("high", "max"),
    Low=("low", "min"),
    Close=("close", "last"),
    sp_sum=("sp_sum", "sum"),
    sp_cnt=("sp_cnt", "sum"),
)
agg["Spread"] = (agg["sp_sum"] / agg["sp_cnt"]).round(3)
agg = agg[["Open", "High", "Low", "Close", "Spread"]]
agg.index = agg.index.tz_convert("America/New_York")
agg.index.name = "Timestamp"

agg.to_csv(OUT_CSV)
print(f"\nListo! {len(agg):,} velas de 5m guardadas en: {OUT_CSV}")
print(f"Rango: {agg.index[0]} -> {agg.index[-1]}")
