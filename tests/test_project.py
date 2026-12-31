from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.data.extract_data import parse_report_date, extract_row
from src.features.build_features import build_features


ROOT = Path(__file__).resolve().parents[1]


def test_verified_source_line_extracts_current_price():
    line = "Carrot 1 kg. 313.83 464.29 517.24 64.8% 11.4% 480.00 560.00"
    row = extract_row(
        line, "Carrot", "Carrot", date(2026, 11, 1), "sample.pdf", 1,
        "https://www.statistics.gov.lk/Resource/en/InflationAndPrices/retail/sample.pdf",
    )
    assert row is not None
    assert row["average_retail_price_lkr"] == pytest.approx(517.24)
    assert row["minimum_price_lkr"] == pytest.approx(480.00)
    assert row["maximum_price_lkr"] == pytest.approx(560.00)
    assert row["district"] == "Colombo"


def test_report_date_parsing():
    title = "OPEN MARKET WEEKLY AVERAGE RETAIL PRICES - 3rd Week of February 2026"
    assert parse_report_date(title, "DCSB-WRP-2026-02-W3.pdf") == date(2026, 2, 15)


def test_duplicate_removal():
    data = ROOT / "data" / "processed" / "sri_lanka_weekly_food_prices.csv"
    if not data.exists():
        pytest.skip("Processed data not yet created")
    df = pd.read_csv(data)
    subset = ["observation_date", "product_name", "district", "measurement_unit"]
    assert not df.duplicated(subset=subset).any()


def test_missing_and_negative_prices():
    data = ROOT / "data" / "processed" / "sri_lanka_weekly_food_prices.csv"
    if not data.exists():
        pytest.skip("Processed data not yet created")
    df = pd.read_csv(data)
    assert df["average_retail_price_lkr"].notna().all()
    assert (df["average_retail_price_lkr"] >= 0).all()


def test_ml_target_alignment():
    data = ROOT / "data" / "processed" / "food_price_ml_dataset.csv"
    if not data.exists():
        pytest.skip("ML dataset not yet created")
    df = pd.read_csv(data)
    assert "next_week_price" in df
    assert df["next_week_price"].notna().all()
    assert (df["next_week_price"] >= 0).all()


def test_feature_builder_has_no_infinite_values():
    data = ROOT / "data" / "processed" / "sri_lanka_weekly_food_prices.csv"
    if not data.exists():
        pytest.skip("Processed data not yet created")
    frame = build_features()
    numeric = frame.select_dtypes(include="number")
    assert not numeric.isin([float("inf"), float("-inf")]).any().any()


def test_model_load_and_prediction_are_valid():
    model_path = ROOT / "models" / "lankaprice_model.joblib"
    ml_path = ROOT / "data" / "processed" / "food_price_ml_dataset.csv"
    if not model_path.exists() or not ml_path.exists():
        pytest.skip("Model and ML dataset not yet created")
    artifact = joblib.load(model_path)
    frame = pd.read_csv(ml_path)
    row = frame.iloc[[0]][artifact["features"]]
    prediction = artifact["model"].predict(row)
    assert len(prediction) == 1
    assert prediction[0] >= 0
    assert prediction[0] == prediction[0]
