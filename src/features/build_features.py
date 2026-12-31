from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sri_lanka_weekly_food_prices.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "food_price_ml_dataset.csv"


def build_features() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["observation_date"])
    df = df.sort_values(["product_name", "district", "observation_date"])

    frames = []
    for (product, district), group in df.groupby(["product_name", "district"], sort=False):
        group = group.copy().sort_values("observation_date")
        group = group.drop_duplicates("observation_date")
        group["price_lag_1"] = group["average_retail_price_lkr"].shift(1)
        group["price_lag_2"] = group["average_retail_price_lkr"].shift(2)
        group["price_lag_3"] = group["average_retail_price_lkr"].shift(3)
        group["price_lag_4"] = group["average_retail_price_lkr"].shift(4)
        group["price_lag_8"] = group["average_retail_price_lkr"].shift(8)
        group["rolling_mean_4_weeks"] = group["average_retail_price_lkr"].shift(1).rolling(4).mean()
        group["rolling_mean_8_weeks"] = group["average_retail_price_lkr"].shift(1).rolling(8).mean()
        group["rolling_std_4_weeks"] = group["average_retail_price_lkr"].shift(1).rolling(4).std()
        group["rolling_min_4_weeks"] = group["average_retail_price_lkr"].shift(1).rolling(4).min()
        group["rolling_max_4_weeks"] = group["average_retail_price_lkr"].shift(1).rolling(4).max()
        group["weekly_price_change"] = group["average_retail_price_lkr"].diff()
        group["weekly_percentage_change"] = group["average_retail_price_lkr"].pct_change()
        next_observation = group["average_retail_price_lkr"].shift(-1)
        next_date = group["observation_date"].shift(-1)
        calendar_gap = (next_date - group["observation_date"]).dt.days
        group["next_week_price"] = next_observation.where(calendar_gap.between(1, 14))
        group["current_week_price"] = group["average_retail_price_lkr"]
        group["month"] = group["observation_date"].dt.month
        group["year"] = group["observation_date"].dt.year
        group["week_of_year"] = group["observation_date"].dt.isocalendar().week.astype(int)
        group["quarter"] = group["observation_date"].dt.quarter
        group["month_sin"] = np.sin(2 * np.pi * group["month"] / 12)
        group["month_cos"] = np.cos(2 * np.pi * group["month"] / 12)
        group["week_sin"] = np.sin(2 * np.pi * group["week_of_year"] / 52)
        group["week_cos"] = np.cos(2 * np.pi * group["week_of_year"] / 52)
        frames.append(group)

    ml = pd.concat(frames, ignore_index=True)
    ml = ml[ml["next_week_price"].notna()]
    ml = ml.replace([np.inf, -np.inf], np.nan)
    ml = ml.dropna(subset=[
        "price_lag_1", "price_lag_2", "price_lag_3", "price_lag_4",
        "rolling_mean_4_weeks", "rolling_mean_8_weeks"
    ])
    ml = ml.sort_values(["observation_date", "product_name"])
    ml.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(ml)} ML rows to {OUTPUT_PATH}")
    return ml


if __name__ == "__main__":
    build_features()
