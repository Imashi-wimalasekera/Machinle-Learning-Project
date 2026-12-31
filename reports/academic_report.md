# LankaPrice AI – Academic Report

## 1. Introduction
This project develops an explainable machine-learning application for forecasting one week ahead average retail food prices in Sri Lanka. It uses real weekly reports published by the Department of Census and Statistics.

## 2. Problem statement
Retail prices vary between weeks and products. The assignment requires an original Sri Lankan dataset, a suitable advanced model, explainability, a Streamlit application and local deployment.

## 3. Relevance to Sri Lanka
The system can support public awareness of short-term retail food-price movements. It is limited to Colombo District and must not be interpreted as a national forecast.

## 4. Aim and objectives
The aim is to create a reproducible Colombo food-retail price forecasting system. Objectives include authentic data collection, cleaning, chronological validation, model comparison, explainability and dashboard deployment.

## 5. Data source identification
The primary source is the Department of Census and Statistics Open Market Weekly Average Retail Prices page: https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices

The source provides PDF reports for main markets in Colombo District. A maximum of 237 reports from January 2022 through December 2026 were discovered and downloaded successfully. Report names follow `DCSB-WRP-YYYY-MM-W#.pdf`.

## 6. Custom dataset creation methodology
The collector discovered PDF links, normalized the resource URL, checked for duplicate downloads and recorded checksums in `data/metadata/source_manifest.csv`. PDF text was inspected and selected product rows were extracted. The first major dataset contained 4,941 interim observations. After validation and duplicate removal, 4,933 observations were retained.

## 7. Data preprocessing
The process normalized observation dates and product names, preserved measurement units, validated LKR prices as nonnegative values, and removed duplicate product/date/geographic observations. Missing values were retained or reported rather than synthesized.

## 8. Exploratory data analysis
The dataset contains 20 unique products and 4,933 rows. It covers Colombo District and 2022–2026. Quality and extraction reports are available in `data/metadata/`. Genuine spikes are retained and analyzed rather than silently deleted.

## 9. Feature engineering
The prediction task aligns each product observation with its following actual observation within 14 days. Features include lags 1, 2, 3, 4 and 8, 4- and 8-week rolling aggregates, weekly change, cyclic calendar encodings and product/category/unit/district fields. The engineered dataset contains 4,492 rows.

## 10. Model selection
Models compared were naive persistence, Linear Regression, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, CatBoost and LightGBM. Simple models act as baselines; Extra Trees and gradient-based methods are advanced alternatives.

## 11. Hyperparameter tuning
A practical configuration was used and fixed random seeds were applied. CatBoost used 500 iterations, learning rate 0.05 and depth 8. LightGBM used 300 estimators and 31 leaves. Extra Trees used 250 estimators and depth 14.

## 12. Evaluation methodology
Unique reporting dates were split chronologically: 70% training, 15% validation and 15% test. Each reporting date remains wholly within one split. Metrics are MAE, RMSE, R², MAPE and WAPE.

## 13. Experimental results
The actual test results are:

- Naive Persistence: MAE 35.78 LKR, RMSE 90.58 LKR, R² 0.881
- Extra Trees: MAE 39.65 LKR, RMSE 86.51 LKR, R² 0.891
- Random Forest: MAE 41.44 LKR, RMSE 93.47 LKR, R² 0.873
- CatBoost: MAE 42.11 LKR, RMSE 91.58 LKR, R² 0.878
- HistGradientBoosting: MAE 43.36 LKR, RMSE 89.09 LKR, R² 0.884
- LightGBM: MAE 45.79 LKR, RMSE 89.46 LKR, R² 0.884
- Linear Regression: MAE 46.67 LKR, RMSE 87.09 LKR, R² 0.890
- Decision Tree: MAE 53.37 LKR, RMSE 108.14 LKR, R² 0.830

The naive persistence baseline was strongest on test MAE. Extra Trees was the lowest-MAE fitted advanced model but did not improve on persistence.

## 14. Explainable AI
The saved Extra Trees model exposes tree feature importances. The dashboard presents top feature patterns and clearly states that feature importance is not causal evidence.

## 15. System architecture
The pipeline consists of collection, extraction, preprocessing, feature construction, chronological training, model artifact saving and Streamlit presentation.

## 16. Application implementation
The Streamlit application includes overview, prediction, historical analysis, model performance, dataset explorer and project information pages.

## 17. Deployment
The application ran locally and returned HTTP 200 from Streamlit on port 8501. It loads `models/lankaprice_model.joblib` and does not retrain during startup.

## 18. Limitations
Coverage is Colombo only, source gaps are not fabricated, some reports need manual extraction review, external supply and weather variables are not included, and short-term shocks can reduce accuracy.

## 19. Future improvements
Future work could expand geographic coverage, add validated rainfall and holiday indicators, tune models with expanding-window cross-validation, improve PDF layouts and publish the dataset after source redistribution review.

## 20. Conclusion
The project produced a verified custom Sri Lankan Colombo District dataset, a complete forecasting pipeline and a working Streamlit application. It also demonstrated that persistence is a strong benchmark and that advanced models must be evaluated rather than assumed superior.

## 21. References
1. Department of Census and Statistics, Sri Lanka, “Open Market Weekly Average Retail Prices,” https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices
2. scikit-learn developers, scikit-learn documentation.
3. CatBoost developers, CatBoost documentation.
4. LightGBM developers, LightGBM documentation.
5. Streamlit developers, Streamlit documentation.
