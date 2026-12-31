# LankaPrice AI

**LankaPrice AI** is a Streamlit machine-learning application that forecasts the following week's average retail food price in Sri Lanka. The project uses real weekly reports published by the Department of Census and Statistics for main markets in Colombo District.

## Dataset

- Official source: https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices
- Collection period: January 2022 to December 2026
- Source reports downloaded: 237
- Processed observations: 4,933
- ML-ready observations: 4,492
- Final dataset: `data/processed/sri_lanka_weekly_food_prices.csv`
- Dataset documentation: `DATA_CARD.md`

The dataset is Colombo District only and is not a national Sri Lankan price dataset.

## Main results

Models were compared with chronological 70%/15%/15% train, validation and test splits.

| Model | Test MAE (LKR) | Test RMSE (LKR) | Test R² |
|---|---:|---:|---:|
| Naive persistence | 35.78 | 90.58 | 0.881 |
| Extra Trees | 39.65 | 86.51 | 0.891 |
| Random Forest | 41.44 | 93.47 | 0.873 |
| CatBoost | 42.11 | 91.58 | 0.878 |
| HistGradientBoosting | 43.36 | 89.09 | 0.884 |
| LightGBM | 45.79 | 89.46 | 0.884 |
| Linear Regression | 46.67 | 87.09 | 0.890 |
| Decision Tree | 53.37 | 108.14 | 0.830 |

The naive persistence baseline had the lowest test MAE. Extra Trees was selected as the fitted advanced application model because it was the lowest-MAE fitted model; it did not outperform persistence on test MAE.

## Setup

### Windows
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python src/data/collect_data.py
python src/data/extract_data.py
python src/data/preprocess_data.py
python src/features/build_features.py
python src/models/evaluate_models.py
streamlit run app.py
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/data/collect_data.py
python src/data/extract_data.py
python src/data/preprocess_data.py
python src/features/build_features.py
python src/models/evaluate_models.py
streamlit run app.py
```

## Project structure

```text
app.py
pages/
config/
data/raw/
data/interim/
data/processed/
data/metadata/
src/data/
src/features/
src/models/
models/
reports/
tests/
notebooks/
```

## Testing

```bash
pytest -q
```

## Deployment

Local deployment uses `streamlit run app.py`. For Streamlit Community Cloud, publish this repository publicly and set the main file to `app.py`. Include processed data and the saved model in the repository.
