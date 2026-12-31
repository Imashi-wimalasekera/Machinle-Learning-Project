import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "extracted_food_prices.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "sri_lanka_weekly_food_prices.csv"
QUALITY_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_quality_report.md"


def preprocess() -> pd.DataFrame:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INTERIM_PATH)

    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")
    df["week_start_date"] = pd.to_datetime(df["week_start_date"], errors="coerce")
    df["week_end_date"] = pd.to_datetime(df["week_end_date"], errors="coerce")
    df["product_name"] = df["product_name"].astype("string").str.strip()
    df["district"] = df["district"].fillna("Colombo").str.strip()
    df["measurement_unit"] = df["measurement_unit"].astype("string").str.strip()
    df["measurement_unit"] = df["measurement_unit"].str.replace(r"\s+", " ", regex=True)
    df["average_retail_price_lkr"] = pd.to_numeric(
        df["average_retail_price_lkr"], errors="coerce"
    )
    df["minimum_price_lkr"] = pd.to_numeric(df["minimum_price_lkr"], errors="coerce")
    df["maximum_price_lkr"] = pd.to_numeric(df["maximum_price_lkr"], errors="coerce")

    before = len(df)
    df = df.drop_duplicates(
        subset=["observation_date", "product_name", "district", "measurement_unit"]
    )
    df = df[df["average_retail_price_lkr"].notna()]
    df = df[df["average_retail_price_lkr"] >= 0]
    df = df[df["observation_date"].notna()]
    df = df.sort_values(["product_name", "district", "observation_date"])

    missing = df.isna().sum()
    missing_text = "\n".join(
        f"- `{column}`: {int(count)} missing ({count / len(df):.2%})"
        if len(df) else f"- `{column}`: {int(count)} missing"
        for column, count in missing.items()
    )
    outliers = {}
    for product, group in df.groupby("product_name"):
        q1 = group["average_retail_price_lkr"].quantile(0.25)
        q3 = group["average_retail_price_lkr"].quantile(0.75)
        iqr = q3 - q1
        count = int(
            ((group["average_retail_price_lkr"] < q1 - 3 * iqr) |
             (group["average_retail_price_lkr"] > q3 + 3 * iqr)).sum()
        )
        if count:
            outliers[str(product)] = count

    report = [
        "# Dataset Quality Report",
        "",
        f"- Original interim rows: {before}",
        f"- Final processed rows: {len(df)}",
        f"- Duplicates removed: {before - len(df)}",
        f"- Unique products: {df['product_name'].nunique()}",
        f"- Geographic coverage: {', '.join(sorted(df['district'].dropna().unique().astype(str)))}",
        f"- Date coverage: {df['observation_date'].min()} to {df['observation_date'].max()}",
        "",
        "## Missing values",
        missing_text,
        "",
        "## Conservative outlier flags",
        "",
        "Genuine price spikes were retained. The following counts are IQR-3 diagnostic flags only:",
        "",
    ]
    if outliers:
        report.extend([f"- `{product}`: {count} potential outliers" for product, count in outliers.items()])
    else:
        report.append("- No IQR-3 flags detected.")
    QUALITY_PATH.write_text("\n".join(report), encoding="utf-8")
    df.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")

    data_dictionary = pd.DataFrame(
        [
            ("observation_date", "date", "Reporting week date", "ISO 8601", "2026-11-01", "Derived from official report title"),
            ("week_start_date", "date", "Start of reporting week", "ISO 8601", "2026-11-01", "Derived from report title"),
            ("week_end_date", "date", "End of reporting week", "ISO 8601", "2026-11-07", "Derived from report title"),
            ("year", "integer", "Observation year", "year", "2026", "Derived"),
            ("month", "integer", "Observation month", "month number", "11", "Derived"),
            ("week_number", "integer", "Week number within month", "1-5", "1", "Derived"),
            ("product_name", "string", "Standardized food product name", "text", "Carrot", "Standardized from PDF item name"),
            ("product_category", "string", "Broad product category", "text", "Vegetable", "Derived"),
            ("district", "string", "Geographic reporting area", "text", "Colombo", "Official report coverage"),
            ("market_name", "string", "Market coverage label", "text", "Main Markets in Colombo District", "Official report"),
            ("measurement_unit", "string", "Original unit preserved", "text", "1 kg.", "Extracted from PDF"),
            ("average_retail_price_lkr", "float", "Weekly average retail price", "LKR", "517.24", "Extracted from official PDF"),
            ("minimum_price_lkr", "float", "Minimum reported price", "LKR", "480.00", "Extracted when available"),
            ("maximum_price_lkr", "float", "Maximum reported price", "LKR", "560.00", "Extracted when available"),
            ("source_url", "string", "Official report URL", "URL", "https://www.statistics.gov.lk/", "Official DCS source"),
            ("source_filename", "string", "Original report filename", "text", "DCSB-WRP-2026-11-W1.pdf", "Official report"),
            ("source_page_number", "integer", "PDF page containing observation", "page", "1", "Extracted"),
        ],
        columns=["column_name", "data_type", "description", "unit", "example_value", "source_or_derivation"],
    )
    data_dictionary.to_csv(PROJECT_ROOT / "data" / "metadata" / "data_dictionary.csv", index=False)
    print(f"Saved {len(df)} processed rows to {OUTPUT_PATH}")
    return df


if __name__ == "__main__":
    preprocess()
