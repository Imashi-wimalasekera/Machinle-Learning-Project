# LankaPrice AI Model Card

## Intended use
Academic demonstration of a next-week average retail price forecast for selected food products in Colombo District.

## Target
`next_week_price`: average retail price in LKR for the actual following calendar observation, aligned by product and district.

## Features
Product/category/unit/district, calendar encodings, current price, lags 1/2/3/4/8, 4-week and 8-week rolling aggregates, weekly change and weekly percentage change.

## Validation
Chronological split by reporting date:
- Training: first 70%
- Validation: next 15%
- Test: final 15%
- All observations for the same reporting date remain in the same split.

## Hyperparameters
- Extra Trees: 250 estimators, maximum depth 14, minimum samples leaf 2, fixed seed 42.
- Random Forest: 250 estimators, maximum depth 12, minimum samples leaf 3.
- CatBoost: 500 iterations, learning rate 0.05, depth 8, L2 leaf regularization 3.
- LightGBM: 300 estimators, learning rate 0.05, 31 leaves.

## Metrics
MAE, RMSE, R², MAPE and WAPE are saved in `reports/model_evaluation.csv`.

## Actual test result
The naive persistence baseline achieved test MAE 35.78 LKR and test RMSE 90.58 LKR. Extra Trees, saved as `models/lankaprice_model.joblib`, achieved test MAE 39.65 LKR and test RMSE 86.51 LKR.

## Explainability
The application displays relative tree-feature importance and a plain-language forecast summary. Feature importance is associated usage, not causal effect.

## Limitations
- No external weather, transport or supply variables.
- Geographic coverage is Colombo District.
- Forecast quality may degrade during supply shocks.
- The latest report must be recent enough for a meaningful current forecast.
