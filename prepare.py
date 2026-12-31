"""Turn the raw WFP price file into one row per market, food and month."""
import pandas as pd

raw = pd.read_csv("food_prices.csv", low_memory=False)
raw["date"] = pd.to_datetime(raw["date"], errors="coerce")   # also removes the tag row
raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
raw = raw.dropna(subset=["date", "price", "market", "commodity"])
raw = raw[raw["price"] > 0]

parts = []
for (market, commodity, unit, kind), g in raw.groupby(["market", "commodity", "unit", "pricetype"]):
    s = g.set_index("date")["price"].resample("MS").mean()   # missing months stay empty
    d = pd.DataFrame({"price": s, "lag1": s.shift(1), "lag3": s.shift(3),
                      "avg6": s.rolling(6).mean(), "next": s.shift(-1)})
    d["market"] = market
    d["item"] = f"{commodity} ({unit}, {kind})"
    parts.append(d)

data = pd.concat(parts).rename_axis("date").reset_index()
data = data.dropna(subset=["price", "lag1", "lag3", "avg6"])
data.to_csv("clean.csv", index=False)
print(len(data), "rows,", data["market"].nunique(), "markets,", data["item"].nunique(), "items")
print("Data from", data["date"].min().date(), "to", data["date"].max().date())
